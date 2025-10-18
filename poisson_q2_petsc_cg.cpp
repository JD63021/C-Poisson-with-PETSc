// poisson_q2_petsc_cg_mpi_l2quad_scatter.cpp
// Parallel Q2 FEM Poisson on [0,pi]x[0,pi], u=0 on boundary.
// Assembles A with 3-pt Gauss; solves with CG+Jacobi (overridable).
// Computes TRUE L2 error via Gauss quadrature with high-precision accumulation,
// using a one-shot VecScatter to gather all needed nodal values locally
// (avoids repeated VecGetValues under MPI).
//
// Build:
//   mpicxx -std=c++11 poisson_q2_petsc_cg_mpi_l2quad_scatter.cpp $(pkg-config --cflags --libs petsc) -o poisson_q2_petsc_cg_mpi_l2quad_scatter
//
// Run:
//   mpirun -n 4 ./poisson_q2_petsc_cg_mpi_l2quad_scatter -Nx 128 -Ny 128 -ksp_rtol 1e-10 -ksp_monitor

#include <petscksp.h>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>

static inline PetscInt gidx(PetscInt i, PetscInt j, PetscInt nxn) { return i + j*nxn; }

// Q2 1D basis on [0,1]
static inline void phi1D(PetscScalar xi, PetscScalar p[3]) {
  p[0] = 2*xi*xi - 3*xi + 1;
  p[1] = 4*xi - 4*xi*xi;
  p[2] = 2*xi*xi - xi;
}
static inline void dphi1D(PetscScalar xi, PetscScalar dp[3]) {
  dp[0] = 4*xi - 3;
  dp[1] = 4 - 8*xi;
  dp[2] = 4*xi - 1;
}

// K = (B ⊗ A) in x-fastest local ordering
static void kron33(const PetscScalar A[3][3], const PetscScalar B[3][3], PetscScalar K[9][9]) {
  for (int jb=0; jb<3; ++jb)
    for (int ib=0; ib<3; ++ib)
      for (int ja=0; ja<3; ++ja)
        for (int ia=0; ia<3; ++ia) {
          int r = ib + 3*jb;
          int c = ia + 3*ja;
          K[r][c] = B[ib][ia] * A[jb][ja];
        }
}

int main(int argc,char** argv) {
  PetscErrorCode ierr = PetscInitialize(&argc,&argv,NULL,NULL); CHKERRQ(ierr);
  MPI_Comm comm = PETSC_COMM_WORLD;
  int rank=0, size=1; MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&size);

  // --- Parameters ---
  PetscInt Nx=64, Ny=64, m=3, n=3;
  PetscReal Lx=PETSC_PI, Ly=PETSC_PI;
  (void)PetscOptionsGetInt (NULL,NULL,"-Nx",&Nx,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-Ny",&Ny,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-m",&m,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-n",&n,NULL);
  (void)PetscOptionsGetReal(NULL,NULL,"-Lx",&Lx,NULL);
  (void)PetscOptionsGetReal(NULL,NULL,"-Ly",&Ly,NULL);

  const PetscInt nxn = 2*Nx + 1, nyn = 2*Ny + 1, ndof = nxn*nyn;
  const PetscReal hx = Lx/(PetscReal)Nx, hy = Ly/(PetscReal)Ny, hxhy = hx*hy;

  // --- 3-pt Gauss on [0,1] ---
  const PetscReal t[3] = { -std::sqrt(3.0/5.0), 0.0, std::sqrt(3.0/5.0) };
  const PetscReal w[3] = { 5.0/9.0, 8.0/9.0, 5.0/9.0 };
  PetscScalar gp[3], gw[3];
  for (int g=0; g<3; ++g) { gp[g]=(PetscScalar)(0.5*(t[g]+1.0)); gw[g]=(PetscScalar)(0.5*w[g]); }

  // --- 1D M, K on [0,1] ---
  PetscScalar M1[3][3]={{0,0,0},{0,0,0},{0,0,0}}, K1[3][3]={{0,0,0},{0,0,0},{0,0,0}};
  for (int g=0; g<3; ++g) {
    PetscScalar p[3], dp[3]; phi1D(gp[g],p); dphi1D(gp[g],dp);
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
      M1[i][j] += p[i]*p[j]*gw[g];
      K1[i][j] += dp[i]*dp[j]*gw[g];
    }
  }

  // --- Element stiffness (uniform) ---
  PetscScalar MK[9][9], KM[9][9], Ke[9][9];
  kron33(M1,K1,MK);  // My ⊗ Kx
  kron33(K1,M1,KM);  // Ky ⊗ Mx
  for (int r=0;r<9;++r) for (int c=0;c<9;++c)
    Ke[r][c] = (PetscScalar)((hy/hx))*MK[r][c] + (PetscScalar)((hx/hy))*KM[r][c];

  // --- PETSc objects with preallocation ---
  Mat A; Vec b,x;
  const PetscInt d_nz=25, o_nz=25; // safe upper bounds for Q2
  ierr = MatCreateAIJ(comm,PETSC_DECIDE,PETSC_DECIDE,ndof,ndof,d_nz,NULL,o_nz,NULL,&A); CHKERRQ(ierr);
  (void)MatSetOption(A,MAT_SYMMETRIC,PETSC_TRUE);
  (void)MatSetOption(A,MAT_SPD,      PETSC_TRUE);

  ierr = VecCreate(comm,&b); CHKERRQ(ierr);
  ierr = VecSetSizes(b,PETSC_DECIDE,ndof); CHKERRQ(ierr);
  ierr = VecSetFromOptions(b); CHKERRQ(ierr);
  ierr = VecDuplicate(b,&x); CHKERRQ(ierr);
  ierr = VecSet(b,0.0); CHKERRQ(ierr);

  auto ffun = [&](PetscReal X, PetscReal Y)->PetscScalar {
    return (PetscScalar)((m*(PetscInt)m + n*(PetscInt)n) * std::sin((double)m*X) * std::sin((double)n*Y));
  };

  // --- simple strip partition in y for elements ---
  auto split = [&](PetscInt N, int r, int s, PetscInt &bgn, PetscInt &end) {
    PetscInt base = N / s, rem = N % s;
    bgn = r*base + ((r<rem)?r:rem);
    end = bgn + base + (r<rem?1:0);
  };
  PetscInt eyBeg=0, eyEnd=Ny; split(Ny,rank,size,eyBeg,eyEnd);

  std::vector<PetscInt> idxs(9);
  PetscScalar fe[9];

  // --- assemble A and b ---
  for (PetscInt ey=eyBeg; ey<eyEnd; ++ey) {
    const PetscReal y0 = ey*hy;
    for (PetscInt ex=0; ex<Nx; ++ex) {
      const PetscReal x0 = ex*hx;

      int k=0;
      for (int iy=0; iy<3; ++iy)
        for (int ix=0; ix<3; ++ix)
          idxs[k++] = gidx(2*ex+ix, 2*ey+iy, nxn);

      for (int i=0;i<9;++i) fe[i]=0.0;

      for (int gy=0; gy<3; ++gy) {
        PetscScalar py[3]; phi1D(gp[gy], py);
        for (int gx=0; gx<3; ++gx) {
          PetscScalar px[3]; phi1D(gp[gx], px);
          const PetscReal w2 = (PetscReal)PetscRealPart(gw[gx]*gw[gy]);
          const PetscReal X  = x0 + hx*(PetscReal)PetscRealPart(gp[gx]);
          const PetscReal Y  = y0 + hy*(PetscReal)PetscRealPart(gp[gy]);
          const PetscScalar fval = ffun(X,Y);
          int kk=0;
          for (int iy=0; iy<3; ++iy)
            for (int ix=0; ix<3; ++ix)
              fe[kk++] += (PetscScalar)(hxhy*w2) * fval * (py[iy]*px[ix]);
        }
      }

      ierr = MatSetValues(A,9,idxs.data(),9,idxs.data(),&Ke[0][0],ADD_VALUES); CHKERRQ(ierr);
      ierr = VecSetValues(b,9,idxs.data(),fe,ADD_VALUES); CHKERRQ(ierr);
    }
  }
  ierr = MatAssemblyBegin(A,MAT_FINAL_ASSEMBLY); CHKERRQ(ierr);
  ierr = MatAssemblyEnd(A,MAT_FINAL_ASSEMBLY);   CHKERRQ(ierr);
  ierr = VecAssemblyBegin(b); CHKERRQ(ierr);
  ierr = VecAssemblyEnd(b);   CHKERRQ(ierr);

  // --- Dirichlet BCs: zero rows + unit diag on boundary ---
  {
    std::vector<PetscInt> bnd; bnd.reserve(2*nxn + 2*(nyn-2));
    for (PetscInt i=0;i<nxn;++i){ bnd.push_back(gidx(i,0,nxn)); bnd.push_back(gidx(i,nyn-1,nxn)); }
    for (PetscInt j=1;j<nyn-1;++j){ bnd.push_back(gidx(0,j,nxn)); bnd.push_back(gidx(nxn-1,j,nxn)); }
    ierr = MatZeroRows(A,(PetscInt)bnd.size(),bnd.data(),1.0,NULL,b); CHKERRQ(ierr);
  }

  // --- KSP: CG + Jacobi (overridable by options) ---
  KSP ksp; PC pc;
  ierr = KSPCreate(comm,&ksp); CHKERRQ(ierr);
  ierr = KSPSetOperators(ksp,A,A); CHKERRQ(ierr);
  ierr = KSPGetPC(ksp,&pc); CHKERRQ(ierr);
  ierr = KSPSetType(ksp,KSPCG); CHKERRQ(ierr);
  ierr = PCSetType(pc,PCJACOBI); CHKERRQ(ierr);
  ierr = KSPSetTolerances(ksp,1e-10,PETSC_DEFAULT,PETSC_DEFAULT,200000); CHKERRQ(ierr);
  ierr = KSPSetFromOptions(ksp); CHKERRQ(ierr);
  ierr = KSPSolve(ksp,b,x); CHKERRQ(ierr);

  // ============================================================
  // TRUE L2 error via Gauss quadrature with one-shot scatter
  // ============================================================

  // 1) Build the set of all global node indices needed by this rank's elements
  std::vector<PetscInt> needed; needed.reserve((size_t)( (2*Nx+1) * (2*(eyEnd-eyBeg)+1) )); // rough
  for (PetscInt ey=eyBeg; ey<eyEnd; ++ey) {
    for (PetscInt ex=0; ex<Nx; ++ex) {
      for (int iy=0; iy<3; ++iy)
        for (int ix=0; ix<3; ++ix) {
          needed.push_back( gidx(2*ex+ix, 2*ey+iy, nxn) );
        }
    }
  }
  std::sort(needed.begin(), needed.end());
  needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
  const PetscInt nNeeded = (PetscInt)needed.size();

  // 2) Scatter those entries of x into a local sequential vector xloc
  IS is_from, is_to;
  ierr = ISCreateGeneral(PETSC_COMM_WORLD, nNeeded, needed.data(), PETSC_COPY_VALUES, &is_from); CHKERRQ(ierr);
  ierr = ISCreateStride (PETSC_COMM_SELF , nNeeded, 0, 1, &is_to  ); CHKERRQ(ierr);

  Vec xloc;
  ierr = VecCreateSeq(PETSC_COMM_SELF, nNeeded, &xloc); CHKERRQ(ierr);

  VecScatter scat;
  ierr = VecScatterCreate(x, is_from, xloc, is_to, &scat); CHKERRQ(ierr);
  ierr = VecScatterBegin(scat, x, xloc, INSERT_VALUES, SCATTER_FORWARD); CHKERRQ(ierr);
  ierr = VecScatterEnd  (scat, x, xloc, INSERT_VALUES, SCATTER_FORWARD); CHKERRQ(ierr);

  ISDestroy(&is_from); ISDestroy(&is_to);
  VecScatterDestroy(&scat);

  // 3) Build a map from global index -> position in xloc
  std::unordered_map<PetscInt,PetscInt> pos;
  pos.reserve((size_t)nNeeded*1.3);
  for (PetscInt i=0; i<nNeeded; ++i) pos[needed[(size_t)i]] = i;

  // 4) Get raw pointer to xloc entries
  const PetscScalar* xarr = nullptr;
  ierr = VecGetArrayRead(xloc, &xarr); CHKERRQ(ierr);

  // 5) High-precision quadrature accumulation
  long double err2_local_ld = 0.0L;

  for (PetscInt ey=eyBeg; ey<eyEnd; ++ey) {
    const long double y0 = (long double)(ey*hy);
    for (PetscInt ex=0; ex<Nx; ++ex) {
      const long double x0 = (long double)(ex*hx);

      // fetch the 9 local nodal values for this element into val9[]
      long double val9[9];
      {
        int k=0;
        for (int iy=0; iy<3; ++iy)
          for (int ix=0; ix<3; ++ix) {
            const PetscInt g = gidx(2*ex+ix, 2*ey+iy, nxn);
            const PetscInt p = pos[g]; // must exist
            val9[k++] = (long double)PetscRealPart( xarr[p] );
          }
      }

      for (int gy=0; gy<3; ++gy) {
        PetscScalar pyS[3]; phi1D(gp[gy], pyS);
        long double py[3] = {
          (long double)PetscRealPart(pyS[0]),
          (long double)PetscRealPart(pyS[1]),
          (long double)PetscRealPart(pyS[2])
        };
        for (int gx=0; gx<3; ++gx) {
          PetscScalar pxS[3]; phi1D(gp[gx], pxS);
          long double px[3] = {
            (long double)PetscRealPart(pxS[0]),
            (long double)PetscRealPart(pxS[1]),
            (long double)PetscRealPart(pxS[2])
          };
          const long double w2 = (long double)PetscRealPart(gw[gx]*gw[gy]);
          const long double X  = x0 + (long double)hx * (long double)PetscRealPart(gp[gx]);
          const long double Y  = y0 + (long double)hy * (long double)PetscRealPart(gp[gy]);

          // FE value uh at (X,Y)
          long double uh = 0.0L; int kk=0;
          for (int iy=0; iy<3; ++iy)
            for (int ix=0; ix<3; ++ix)
              uh += (py[iy]*px[ix]) * val9[kk++];

          const long double ue   = std::sin((long double)m*X) * std::sin((long double)n*Y);
          const long double diff = uh - ue;
          err2_local_ld += diff*diff * w2 * (long double)hxhy;
        }
      }
    }
  }

  ierr = VecRestoreArrayRead(xloc, &xarr); CHKERRQ(ierr);
  VecDestroy(&xloc);

  // 6) Reduce to PetscReal and take sqrt
  PetscReal err2_local_d = (PetscReal)err2_local_ld;
  PetscReal err2_global_d = 0.0;
  MPI_Allreduce(&err2_local_d,&err2_global_d,1,MPIU_REAL,MPIU_SUM,comm);
  if (err2_global_d < 0) err2_global_d = 0; // guard tiny negatives
  const PetscReal L2err = std::sqrt(err2_global_d);

  if (!rank)
    PetscPrintf(comm,"Q2 FEM (CG+Jacobi/Hypre, MPI) | ranks=%d | Nx=%d Ny=%d | L2(true, quad+scatter+HP) = %.6e\n",
                size,(int)Nx,(int)Ny,(double)L2err);

  // --- Cleanup ---
  KSPDestroy(&ksp);
  VecDestroy(&x); VecDestroy(&b);
  MatDestroy(&A);
  PetscFinalize();
  return 0;
}

