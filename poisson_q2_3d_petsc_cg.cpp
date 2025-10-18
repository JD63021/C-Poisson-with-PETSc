// poisson_q2_3d_petsc_cg.cpp
// Parallel Q2 FEM Poisson on [0,1]^3 with homogeneous Dirichlet BCs.
// u(x,y,z) = sin(mx*pi*x) sin(my*pi*y) sin(mz*pi*z)
// Assembles A (27x27 per element), solves with CG (PC selectable via -pc_type),
// and computes the TRUE L2 error via 3x3x3 Gauss with a one-shot VecScatter
// and high-precision accumulation.
//
// Build:
//   mpicxx -std=c++11 poisson_q2_3d_petsc_cg.cpp $(pkg-config --cflags --libs petsc) -o poisson_q2_3d_petsc_cg
//
// Example run:
//   mpirun -n 8 ./poisson_q2_3d_petsc_cg -Nx 20 -Ny 20 -Nz 20 -ksp_type cg -pc_type none -ksp_rtol 1e-6 -ksp_converged_reason

#include <petscksp.h>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>

static inline PetscInt gidx(PetscInt i, PetscInt j, PetscInt k, PetscInt nxn, PetscInt nyn) {
  return i + j*nxn + k*nxn*nyn; // x-fastest, then y, then z
}

// Q2 basis on [0,1]
static inline void phi1D(PetscScalar xi, PetscScalar p[3]) {
  p[0]=2*xi*xi - 3*xi + 1;
  p[1]=4*xi - 4*xi*xi;
  p[2]=2*xi*xi - xi;
}
static inline void dphi1D(PetscScalar xi, PetscScalar dp[3]) {
  dp[0]=4*xi - 3;
  dp[1]=4 - 8*xi;
  dp[2]=4*xi - 1;
}

// K = (C ⊗ B ⊗ A) for 3x3 A,B,C (x-fastest local ordering)
static void kron3(const PetscScalar A[3][3], const PetscScalar B[3][3], const PetscScalar C[3][3],
                  PetscScalar K[27][27]) {
  for (int cz=0; cz<3; ++cz)
    for (int cy=0; cy<3; ++cy)
      for (int cx=0; cx<3; ++cx)
        for (int rz=0; rz<3; ++rz)
          for (int ry=0; ry<3; ++ry)
            for (int rx=0; rx<3; ++rx) {
              int row = rx + 3*ry + 9*rz;
              int col = cx + 3*cy + 9*cz;
              K[row][col] = C[rz][cz] * B[ry][cy] * A[rx][cx];
            }
}

int main(int argc,char** argv) {
  PetscErrorCode ierr = PetscInitialize(&argc,&argv,NULL,NULL); CHKERRQ(ierr);
  MPI_Comm comm = PETSC_COMM_WORLD;
  int rank=0, size=1; MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&size);

  // --- Parameters ---
  PetscInt Nx=10, Ny=10, Nz=10;
  PetscInt mx=2, my=3, mz=4;        // sine mode integers
  PetscReal Lx=1.0, Ly=1.0, Lz=1.0; // domain [0,1]^3 by default
  (void)PetscOptionsGetInt (NULL,NULL,"-Nx",&Nx,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-Ny",&Ny,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-Nz",&Nz,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-mx",&mx,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-my",&my,NULL);
  (void)PetscOptionsGetInt (NULL,NULL,"-mz",&mz,NULL);
  (void)PetscOptionsGetReal(NULL,NULL,"-Lx",&Lx,NULL);
  (void)PetscOptionsGetReal(NULL,NULL,"-Ly",&Ly,NULL);
  (void)PetscOptionsGetReal(NULL,NULL,"-Lz",&Lz,NULL);

  const PetscInt nxn = 2*Nx + 1, nyn = 2*Ny + 1, nzn = 2*Nz + 1;
  const PetscInt ndof = nxn*nyn*nzn;
  const PetscReal hx = Lx/(PetscReal)Nx, hy = Ly/(PetscReal)Ny, hz = Lz/(PetscReal)Nz;
  const PetscReal vol = hx*hy*hz;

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

  // --- Element stiffness Ke (27x27) ---
  PetscScalar KxTerm[27][27], KyTerm[27][27], KzTerm[27][27], Ke[27][27];
  // (Mz ⊗ My ⊗ Kx) * (hy*hz/hx)
  kron3(K1, M1, M1, KxTerm);
  // (Mz ⊗ Ky ⊗ Mx) * (hx*hz/hy)
  kron3(M1, K1, M1, KyTerm);
  // (Kz ⊗ My ⊗ Mx) * (hx*hy/hz)
  kron3(M1, M1, K1, KzTerm);
  for (int r=0;r<27;++r) for (int c=0;c<27;++c)
    Ke[r][c] = (PetscScalar)((hy*hz/hx))*KxTerm[r][c]
             + (PetscScalar)((hx*hz/hy))*KyTerm[r][c]
             + (PetscScalar)((hx*hy/hz))*KzTerm[r][c];

  // --- PETSc objects ---
  Mat A; Vec b,x;
  // Q2 3D stencil is large; use a safe preallocation hint
  const PetscInt d_nz=125, o_nz=125;
  ierr = MatCreateAIJ(comm,PETSC_DECIDE,PETSC_DECIDE,ndof,ndof,d_nz,NULL,o_nz,NULL,&A); CHKERRQ(ierr);
  (void)MatSetOption(A,MAT_SYMMETRIC,PETSC_TRUE);
  (void)MatSetOption(A,MAT_SPD,      PETSC_TRUE);

  ierr = VecCreate(comm,&b); CHKERRQ(ierr);
  ierr = VecSetSizes(b,PETSC_DECIDE,ndof); CHKERRQ(ierr);
  ierr = VecSetFromOptions(b); CHKERRQ(ierr);
  ierr = VecDuplicate(b,&x); CHKERRQ(ierr);
  ierr = VecSet(b,0.0); CHKERRQ(ierr);

  // MMS functions
  const double pi = 3.1415926535897932384626433832795;
  auto ua = [&](double X,double Y,double Z)->double{
    return std::sin(mx*pi*X)*std::sin(my*pi*Y)*std::sin(mz*pi*Z);
  };
  auto ff = [&](double X,double Y,double Z)->double{
    const double lam = (mx*pi)*(mx*pi) + (my*pi)*(my*pi) + (mz*pi)*(mz*pi);
    return lam*ua(X,Y,Z);
  };

  // --- Split elements along z per rank ---
  auto split = [&](PetscInt N, int r, int s, PetscInt &bgn, PetscInt &end) {
    PetscInt base = N / s, rem = N % s;
    bgn = r*base + ((r<rem)? r : rem);
    end = bgn + base + (r<rem?1:0);
  };
  PetscInt ezBeg=0, ezEnd=Nz; split(Nz,rank,size,ezBeg,ezEnd);

  std::vector<PetscInt> idxs(27);
  PetscScalar fe[27];

  // --- Assembly of A and b ---
  for (PetscInt ez=ezBeg; ez<ezEnd; ++ez) {
    const PetscReal z0 = (PetscReal)ez*hz;
    for (PetscInt ey=0; ey<Ny; ++ey) {
      const PetscReal y0 = (PetscReal)ey*hy;
      for (PetscInt ex=0; ex<Nx; ++ex) {
        const PetscReal x0 = (PetscReal)ex*hx;

        int k=0;
        for (int kz=0;kz<3;++kz)
          for (int ky=0;ky<3;++ky)
            for (int kx=0;kx<3;++kx)
              idxs[k++] = gidx(2*ex+kx, 2*ey+ky, 2*ez+kz, nxn, nyn);

        for (int i=0;i<27;++i) fe[i]=0.0;

        for (int gz=0; gz<3; ++gz) {
          PetscScalar pzS[3]; phi1D(gp[gz], pzS);
          for (int gy=0; gy<3; ++gy) {
            PetscScalar pyS[3]; phi1D(gp[gy], pyS);
            for (int gx=0; gx<3; ++gx) {
              PetscScalar pxS[3]; phi1D(gp[gx], pxS);
              const double w3 = (double)PetscRealPart(gw[gx]*gw[gy]*gw[gz]);

              const double X = (double)(x0 + hx*(PetscReal)PetscRealPart(gp[gx]));
              const double Y = (double)(y0 + hy*(PetscReal)PetscRealPart(gp[gy]));
              const double Z = (double)(z0 + hz*(PetscReal)PetscRealPart(gp[gz]));
              const double fval = ff(X,Y,Z);

              int kk=0;
              for (int kz=0;kz<3;++kz)
                for (int ky=0;ky<3;++ky)
                  for (int kx=0;kx<3;++kx) {
                    const PetscScalar Ni = pzS[kz]*pyS[ky]*pxS[kx];
                    fe[kk++] += (PetscScalar)(vol*w3) * (PetscScalar)fval * Ni;
                  }
            }
          }
        }

        ierr = MatSetValues(A,27,idxs.data(),27,idxs.data(),&Ke[0][0],ADD_VALUES); CHKERRQ(ierr);
        ierr = VecSetValues(b,27,idxs.data(),fe,ADD_VALUES); CHKERRQ(ierr);
      }
    }
  }
  ierr = MatAssemblyBegin(A,MAT_FINAL_ASSEMBLY); CHKERRQ(ierr);
  ierr = MatAssemblyEnd(A,MAT_FINAL_ASSEMBLY);   CHKERRQ(ierr);
  ierr = VecAssemblyBegin(b); CHKERRQ(ierr);
  ierr = VecAssemblyEnd(b);   CHKERRQ(ierr);

  // --- Dirichlet boundary rows (u=0) ---
  {
    std::vector<PetscInt> bnd; bnd.reserve( 2*nxn*nyn + 2*nxn*(nzn-2) + 2*nyn*(nzn-2) );
    for (PetscInt j=0;j<nyn;++j)
      for (PetscInt i=0;i<nxn;++i) {
        bnd.push_back(gidx(i,j,0,      nxn,nyn));
        bnd.push_back(gidx(i,j,nzn-1, nxn,nyn));
      }
    for (PetscInt k=1;k<nzn-1;++k)
      for (PetscInt i=0;i<nxn;++i) {
        bnd.push_back(gidx(i,0,      k,nxn,nyn));
        bnd.push_back(gidx(i,nyn-1, k,nxn,nyn));
      }
    for (PetscInt k=1;k<nzn-1;++k)
      for (PetscInt j=1;j<nyn-1;++j) {
        bnd.push_back(gidx(0,      j,k,nxn,nyn));
        bnd.push_back(gidx(nxn-1, j,k,nxn,nyn));
      }
    ierr = MatZeroRows(A,(PetscInt)bnd.size(),bnd.data(),1.0,NULL,b); CHKERRQ(ierr);
  }

  // --- KSP: CG + (options-selectable PC) ---
  KSP ksp; PC pc;
  ierr = KSPCreate(comm,&ksp); CHKERRQ(ierr);
  ierr = KSPSetOperators(ksp,A,A); CHKERRQ(ierr);
  ierr = KSPGetPC(ksp,&pc); CHKERRQ(ierr);
  ierr = KSPSetType(ksp,KSPCG); CHKERRQ(ierr);
  ierr = PCSetType(pc,PCJACOBI); CHKERRQ(ierr); // override with -pc_type hypre (boomeramg) or -pc_type none
  ierr = KSPSetTolerances(ksp,1e-6,PETSC_DEFAULT,PETSC_DEFAULT,200000); CHKERRQ(ierr);
  ierr = KSPSetFromOptions(ksp); CHKERRQ(ierr);
  ierr = KSPSolve(ksp,b,x); CHKERRQ(ierr);

  // ================= TRUE L2 via Gauss (3x3x3) =================
  // One-shot scatter of all needed nodal values for this rank's ez strip.
  std::vector<PetscInt> needed;
  needed.reserve( (size_t)(Nx*Ny*(2*(ezEnd-ezBeg)+1)* (size_t) (2*Nx+1)) ); // rough
  for (PetscInt ez=ezBeg; ez<ezEnd; ++ez)
    for (PetscInt ey=0; ey<Ny; ++ey)
      for (PetscInt ex=0; ex<Nx; ++ex)
        for (int kz=0;kz<3;++kz)
          for (int ky=0;ky<3;++ky)
            for (int kx=0;kx<3;++kx)
              needed.push_back( gidx(2*ex+kx, 2*ey+ky, 2*ez+kz, nxn, nyn) );
  std::sort(needed.begin(), needed.end());
  needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
  const PetscInt nNeeded = (PetscInt)needed.size();

  IS is_from, is_to;
  ierr = ISCreateGeneral(PETSC_COMM_WORLD, nNeeded, needed.data(), PETSC_COPY_VALUES, &is_from); CHKERRQ(ierr);
  ierr = ISCreateStride (PETSC_COMM_SELF , nNeeded, 0, 1, &is_to  ); CHKERRQ(ierr);

  Vec xloc;
  ierr = VecCreateSeq(PETSC_COMM_SELF, nNeeded, &xloc); CHKERRQ(ierr);

  VecScatter scat;
  ierr = VecScatterCreate(x, is_from, xloc, is_to, &scat); CHKERRQ(ierr);
  ierr = VecScatterBegin(scat, x, xloc, INSERT_VALUES, SCATTER_FORWARD); CHKERRQ(ierr);
  ierr = VecScatterEnd  (scat, x, xloc, INSERT_VALUES, SCATTER_FORWARD); CHKERRQ(ierr);
  ISDestroy(&is_from); ISDestroy(&is_to); VecScatterDestroy(&scat);

  std::unordered_map<PetscInt,PetscInt> pos; pos.reserve((size_t)(nNeeded*1.3));
  for (PetscInt i=0;i<nNeeded;++i) pos[needed[(size_t)i]] = i;

  const PetscScalar* xarr=nullptr; ierr = VecGetArrayRead(xloc,&xarr); CHKERRQ(ierr);

  long double err2_local_ld = 0.0L;

  for (PetscInt ez=ezBeg; ez<ezEnd; ++ez) {
    const long double z0 = (long double)((PetscReal)ez*hz);
    for (PetscInt ey=0; ey<Ny; ++ey) {
      const long double y0 = (long double)((PetscReal)ey*hy);
      for (PetscInt ex=0; ex<Nx; ++ex) {
        const long double x0 = (long double)((PetscReal)ex*hx);

        // gather 27 nodal values into val27[]
        long double val27[27];
        {
          int k=0;
          for (int kz=0;kz<3;++kz)
            for (int ky=0;ky<3;++ky)
              for (int kx=0;kx<3;++kx) {
                const PetscInt g = gidx(2*ex+kx, 2*ey+ky, 2*ez+kz, nxn, nyn);
                val27[k++] = (long double)PetscRealPart( xarr[pos[g]] );
              }
        }

        for (int gz=0; gz<3; ++gz) {
          PetscScalar pzS[3]; phi1D(gp[gz], pzS);
          long double pz[3] = {
            (long double)PetscRealPart(pzS[0]),
            (long double)PetscRealPart(pzS[1]),
            (long double)PetscRealPart(pzS[2])
          };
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

              const long double w3 = (long double)PetscRealPart(gw[gx]*gw[gy]*gw[gz]);
              const long double X  = x0 + (long double)hx * (long double)PetscRealPart(gp[gx]);
              const long double Y  = y0 + (long double)hy * (long double)PetscRealPart(gp[gy]);
              const long double Z  = z0 + (long double)hz * (long double)PetscRealPart(gp[gz]);

              // FE value at (X,Y,Z)
              long double uh = 0.0L; int kk=0;
              for (int kz=0;kz<3;++kz)
                for (int ky=0;ky<3;++ky)
                  for (int kx=0;kx<3;++kx)
                    uh += (pz[kz]*py[ky]*px[kx]) * val27[kk++];

              const long double ue = std::sin((long double)mx*pi*X)
                                    * std::sin((long double)my*pi*Y)
                                    * std::sin((long double)mz*pi*Z);
              const long double diff = uh - ue;
              err2_local_ld += diff*diff * w3 * (long double)vol;
            }
          }
        }
      }
    }
  }

  ierr = VecRestoreArrayRead(xloc,&xarr); CHKERRQ(ierr);
  VecDestroy(&xloc);

  PetscReal err2_local_d = (PetscReal)err2_local_ld, err2_global_d=0.0;
  MPI_Allreduce(&err2_local_d,&err2_global_d,1,MPIU_REAL,MPIU_SUM,comm);
  if (err2_global_d < 0) err2_global_d = 0;
  const PetscReal L2err = std::sqrt(err2_global_d);

  if (!rank) {
    PetscPrintf(comm,
      "3D Q2 FEM (CG, MPI) | ranks=%d | Nx=%d Ny=%d Nz=%d | L2(true) = %.6e\n",
      size,(int)Nx,(int)Ny,(int)Nz,(double)L2err);
  }

  // --- Cleanup ---
  KSPDestroy(&ksp);
  VecDestroy(&x); VecDestroy(&b);
  MatDestroy(&A);
  PetscFinalize(); return 0;
}

