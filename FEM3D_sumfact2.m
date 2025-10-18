% Matrix-free PCG for 3D Poisson MMS (Q2 on [0,1]^3)
% -Δu = f, u|∂Ω = 0.  Sum-factorized operator; assemble RHS only.
clear; tic
% ------------------- MMS & domain -------------------
Lx = 1; Ly = 1; Lz = 1;
mx = 2; my = 3; mz = 4;  % integers -> zero BC on [0,1]^3
ua = @(x,y,z) sin(mx*pi*x).*sin(my*pi*y).*sin(mz*pi*z);
ff = @(x,y,z) ((mx*pi)^2 + (my*pi)^2 + (mz*pi)^2).*ua(x,y,z);

% ------------------- mesh (Q2) ----------------------
Nx = 50; Ny = 50; Nz = 50;          % elements per direction
nxn = 2*Nx + 1;  nyn = 2*Ny + 1;  nzn = 2*Nz + 1;   % nodes per direction
xv  = linspace(0,Lx,nxn);
yv  = linspace(0,Ly,nyn);
zv  = linspace(0,Lz,nzn);
hx = Lx/Nx; hy = Ly/Ny; hz = Lz/Nz;

% global index: x-fastest, then y, then z (matches ndgrid order used below)
idx  = @(i,j,k) i + (j-1)*nxn + (k-1)*nxn*nyn;
ndof = nxn*nyn*nzn;

% ------------------- Q2 basis on [0,1] -------------------
phi1D  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; ...
                 4*xi - 4*xi.^2     ; ...
                 2*xi.^2 - xi       ];
dphi1D = @(xi) [ 4*xi - 3 ; ...
                 4 - 8*xi ; ...
                 4*xi - 1 ];

% ------------------- 1D Gauss (3-pt) on [0,1] -------------
t  = [-sqrt(3/5), 0, sqrt(3/5)];
w  = [5/9, 8/9, 5/9];
gp = 0.5*(t+1);      % points in [0,1]
gw = 0.5*w;          % weights for [0,1]
ng = numel(gp);

% 1D reference matrices (mass & stiffness) on [0,1]
Ph  = phi1D(gp);    % 3 x ng
DPh = dphi1D(gp);   % 3 x ng
M1 = zeros(3,3); K1 = zeros(3,3);
for g = 1:ng
    M1 = M1 + (Ph(:,g)*Ph(:,g)')*gw(g);
    K1 = K1 + (DPh(:,g)*DPh(:,g)')*gw(g);
end

% ------------------- Precompute RHS basis (3D tensor) -----
% Columns enumerate (gx,gy,gz) with gx fastest (x-fastest global ordering)
N3D = zeros(27, ng*ng*ng);
W3D = zeros(ng*ng*ng,1);
col = 0;
for gz = 1:ng
  for gy = 1:ng
    for gx = 1:ng
      col = col + 1;
      N3D(:,col) = kron(Ph(:,gz), kron(Ph(:,gy), Ph(:,gx))); % x-fastest
      W3D(col)   = gw(gx)*gw(gy)*gw(gz);
    end
  end
end

% ------------------- Assemble RHS vector only -------------
f = zeros(ndof,1);
for ez = 1:Nz
  kz = (2*ez-1):(2*ez+1); z0 = zv(2*ez-1);
  for ey = 1:Ny
    jy = (2*ey-1):(2*ey+1); y0 = yv(2*ey-1);
    for ex = 1:Nx
      ix = (2*ex-1):(2*ex+1); x0 = xv(2*ex-1);
      [II,JJ,KK] = ndgrid(ix,jy,kz);
      Nloc = idx(II(:), JJ(:), KK(:));

      % Quadrature grid for this element
      Xg = x0 + hx*gp;  Yg = y0 + hy*gp;  Zg = z0 + hz*gp;
      [XX,YY,ZZ] = ndgrid(Xg,Yg,Zg);      % sizes ng x ng x ng (x-fastest)
      Fg = ff(XX,YY,ZZ);                  % ng x ng x ng

      fe = (hx*hy*hz) * (N3D * (W3D .* Fg(:)));  % 27x1
      f(Nloc) = f(Nloc) + fe;
    end
  end
end

% ------------------- Dirichlet mask -----------------------
bnd = false(nxn, nyn, nzn);
bnd([1 end],:,:) = true; bnd(:,[1 end],:) = true; bnd(:,:,[1 end]) = true;
bnd = bnd(:);
free = ~bnd;

% Enforce BCs on RHS
f(bnd) = 0;

% ------------------- Matrix-free operator handle ----------
A_I = @(xI) applyA3D_full_to_interior(xI, free, ndof, Nx, Ny, Nz, hx, hy, hz, M1, K1, idx);

% ------------------- Solve with PCG -----------------------
tol = 1e-6; maxit = 2000;
tSolve = tic;
[uI,flag,relres,iter] = pcg(A_I, f(free), tol, maxit);
tSolve = toc(tSolve);

u = zeros(ndof,1); u(free) = uI;
fprintf('PCG done: flag=%d, iter=%d, relres=%.3e, time=%.2fs\n', flag, iter, relres, tSolve);

% ------------------- L2 error ------------------------------
err2 = 0.0;
for ez = 1:Nz
  kz = (2*ez-1):(2*ez+1); z0 = zv(2*ez-1);
  for ey = 1:Ny
    jy = (2*ey-1):(2*ey+1); y0 = yv(2*ey-1);
    for ex = 1:Nx
      ix = (2*ex-1):(2*ex+1); x0 = xv(2*ex-1);
      [II,JJ,KK] = ndgrid(ix,jy,kz);
      Nloc = idx(II(:), JJ(:), KK(:));
      uloc = u(Nloc);                       % 27x1

      Xg = x0 + hx*gp;  Yg = y0 + hy*gp;  Zg = z0 + hz*gp;
      [XX,YY,ZZ] = ndgrid(Xg,Yg,Zg);

      col = 0;
      for gz = 1:ng
        for gy = 1:ng
          for gx = 1:ng
            col = col + 1;
            uh = N3D(:,col).' * uloc;                        % FE value
            ue = ua(XX(gx,gy,gz), YY(gx,gy,gz), ZZ(gx,gy,gz));
            err2 = err2 + (uh - ue)^2 * W3D(col) * hx*hy*hz;
          end
        end
      end
    end
  end
end
L2err = sqrt(err2);
fprintf('3D Q2 FEM (matrix-free CG) | Nx=%d,Ny=%d,Nz=%d | L2 error = %.6e\n', Nx, Ny, Nz, L2err);

% ------------------- Optional: ParaView export -------------
if exist('write_vtu_hex_from_q2','file')
    outvtu = sprintf('q2_poisson3D_mf_Nx%d_Ny%d_Nz%d.vtu', Nx, Ny, Nz);
    write_vtu_hex_from_q2(xv, yv, zv, u, outvtu);
    fprintf('Wrote %s\n', outvtu);
end
toc

% ================== Local functions ==================
function yI = applyA3D_full_to_interior(xI, freeMask, ndof, Nx, Ny, Nz, hx, hy, hz, M1, K1, idx)
    % Extend interior vector, apply A, restrict back (keeps SPD/symmetry).
    ufull = zeros(ndof,1);
    ufull(freeMask) = xI;
    yfull = applyA3D(ufull, Nx, Ny, Nz, hx, hy, hz, M1, K1, idx);
    yfull(~freeMask) = 0;  % zero out boundary rows to preserve symmetry
    yI = yfull(freeMask);
end

function y = applyA3D(u, Nx, Ny, Nz, hx, hy, hz, M1, K1, idx)
    % Sum-factorized application of global stiffness to vector u (full space).
    % Implements: (hy*hz/hx)*(Mz ⊗ My ⊗ Kx)
    %           + (hx*hz/hy)*(Mz ⊗ Ky ⊗ Mx)
    %           + (hx*hy/hz)*(Kz ⊗ My ⊗ Mx)
    y = zeros(size(u));

    % Pre-alias 1D blocks
    Mx = M1; My = M1; Mz = M1;
    Kx = K1; Ky = K1; Kz = K1;

    for ez = 1:Nz
      kz = (2*ez-1):(2*ez+1);
      for ey = 1:Ny
        jy = (2*ey-1):(2*ey+1);
        for ex = 1:Nx
          ix = (2*ex-1):(2*ex+1);

          [II,JJ,KK] = ndgrid(ix,jy,kz);
          Nloc = idx(II(:), JJ(:), KK(:));     % 27x1 contiguous (x-fastest)
          U = reshape(u(Nloc), [3,3,3]);       % U(i,j,k): x,y,z

          % ---- X-term: (Mz ⊗ My ⊗ Kx)
          W = zeros(3,3,3);
          for k = 1:3
              W(:,:,k) = Kx * U(:,:,k) * My.'; % apply Kx along x, My along y
          end
          RX = reshape(reshape(W, 9, 3) * Mz.', [3,3,3]); % Mz along z

          % ---- Y-term: (Mz ⊗ Ky ⊗ Mx)
          W = zeros(3,3,3);
          for k = 1:3
              W(:,:,k) = Mx * U(:,:,k) * Ky.'; % Mx along x, Ky along y
          end
          RY = reshape(reshape(W, 9, 3) * Mz.', [3,3,3]); % Mz along z

          % ---- Z-term: (Kz ⊗ My ⊗ Mx)
          W = zeros(3,3,3);
          for k = 1:3
              W(:,:,k) = Mx * U(:,:,k) * My.'; % Mx along x, My along y
          end
          RZ = reshape(reshape(W, 9, 3) * Kz.', [3,3,3]); % Kz along z

          rloc = (hy*hz/hx)*RX + (hx*hz/hy)*RY + (hx*hy/hz)*RZ;
          y(Nloc) = y(Nloc) + rloc(:);
        end
      end
    end
end

