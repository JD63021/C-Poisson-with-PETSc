% Matrix-free CG for 2D Poisson MMS (Q2 on [0,pi]x[0,pi])
% -Δu = f, u|∂Ω = 0.  Sum-factorized operator; assemble RHS only.
clear; 
tic
% ------------------ MMS & domain ------------------
Lx = pi; Ly = pi;
m = 3; n = 3;                               % integers -> zero BCs
ua = @(x,y) sin(m*x).*sin(n*y);
ff = @(x,y) (m^2+n^2)*sin(m*x).*sin(n*y);

% ------------------ mesh: Q2 grid -----------------
Nx = 100; Ny = 100;                 % elements per direction
nxn = 2*Nx + 1;  nyn = 2*Ny + 1;  % nodes per direction (Q2)
xv  = linspace(0,Lx,nxn);
yv  = linspace(0,Ly,nyn);
hx = Lx/Nx; hy = Ly/Ny;

% global index: rows=x (fast), cols=y
idx = @(i,j) i + (j-1)*nxn;
ndof = nxn*nyn;

% ------------------ Q2 basis (1D) -----------------
phi1D  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; ...
                 4*xi - 4*xi.^2     ; ...
                 2*xi.^2 - xi       ];
dphi1D = @(xi) [ 4*xi - 3 ; ...
                 4 - 8*xi ; ...                 
                 4*xi - 1 ];

% ------------------ 3-pt Gauss on [0,1] -----------
t = [-sqrt(3/5), 0, sqrt(3/5)]; w = [5/9, 8/9, 5/9];
gp = 0.5*(t+1);         % points in [0,1]
gw = 0.5*w;             % weights for [0,1]
ng = numel(gp);

% 1D reference matrices
Ph  = phi1D(gp);        % 3 x ng
DPh = dphi1D(gp);       % 3 x ng
M1 = zeros(3,3); K1 = zeros(3,3);
for g = 1:ng
    M1 = M1 + (Ph(:,g)*Ph(:,g)')*gw(g);
    K1 = K1 + (DPh(:,g)*DPh(:,g)')*gw(g);
end

% Precompute RHS tensor basis (columns: (gy,gx) with gx fastest)
N2D = zeros(9, ng*ng);  W2D = zeros(ng*ng,1);
col = 0;
for gy = 1:ng
    for gx = 1:ng
        col = col + 1;
        N2D(:,col) = kron(Ph(:,gy), Ph(:,gx));     % x-fastest
        W2D(col)   = gw(gx)*gw(gy);
    end
end

% ------------------ Assemble RHS (vector only) ----
f = zeros(ndof,1);
for ey = 1:Ny
    jy = (2*ey-1):(2*ey+1);    y0 = yv(2*ey-1);
    for ex = 1:Nx
        ix = (2*ex-1):(2*ex+1); x0 = xv(2*ex-1);
        [II,JJ] = ndgrid(ix,jy); Nloc = idx(II(:), JJ(:));

        Xg = x0 + hx*gp;  Yg = y0 + hy*gp;
        [XX,YY] = ndgrid(Xg,Yg);             % ng x ng
        Fg = ff(XX,YY);                       % ng x ng
        fe = (hx*hy) * (N2D * (W2D .* Fg(:)));% 9x1

        f(Nloc) = f(Nloc) + fe;
    end
end

% ------------------ Dirichlet mask ----------------
bnd = false(nxn, nyn);
bnd([1 end],:) = true; bnd(:,[1 end]) = true;
bnd = bnd(:);
free = ~bnd;

% Enforce BCs on RHS
f(bnd) = 0;

% ------------------ Matrix-free operator handle ----
A_I = @(xI) applyA_full_to_interior(xI, free, ndof, Nx, Ny, hx, hy, M1, K1, idx);

% ------------------ Solve with CG ------------------
tol = 1e-6; maxit = 2000;
tic
[uI,flag,relres,iter] = pcg(A_I, f(free), tol, maxit);
toc
u = zeros(ndof,1); u(free) = uI;
fprintf('PCG done: flag=%d, iter=%d, relres=%.3e\n', flag, iter, relres);

% ------------------ L2 error ----------------------
err2 = 0.0;
for ey = 1:Ny
    jy = (2*ey-1):(2*ey+1); y0 = yv(2*ey-1);
    for ex = 1:Nx
        ix = (2*ex-1):(2*ex+1); x0 = xv(2*ex-1);
        [II,JJ] = ndgrid(ix,jy); Nloc = idx(II(:), JJ(:));
        uloc = u(Nloc);

        Xg = x0 + hx*gp;  Yg = y0 + hy*gp;
        [XX,YY] = ndgrid(Xg,Yg);

        col = 0;
        for gy = 1:ng
            for gx = 1:ng
                col = col + 1;
                uh = N2D(:,col).' * uloc;                    % FE value
                ue = ua(XX(gx,gy), YY(gx,gy));
                err2 = err2 + (uh - ue)^2 * W2D(col) * hx*hy;
            end
        end
    end
end
L2err = sqrt(err2);
fprintf('Q2 FEM (matrix-free CG) | Nx=%d, Ny=%d | L2 error = %.6e\n', Nx, Ny, L2err);
% log(L2err)
% log(hx)
toc
% ------------------ Scatter3 plot -----------------
[Xn,Yn] = ndgrid(xv, yv);
figure;
scatter3(Xn(:), Yn(:), u(:), 12, u(:), 'filled'); grid on;
xlabel('x'); ylabel('y'); zlabel('u_h'); title('2D Poisson (matrix-free CG) nodal scatter3');

% ================== Local functions ==================
function yI = applyA_full_to_interior(xI, freeMask, ndof, Nx, Ny, hx, hy, M1, K1, idx)
    % Extend interior vector with zeros on boundary, apply A, restrict back.
    ufull = zeros(ndof,1);
    ufull(freeMask) = xI;
    yfull = applyA(ufull, Nx, Ny, hx, hy, M1, K1, idx);
    yfull(~freeMask) = 0;           % keep symmetry on boundary rows
    yI = yfull(freeMask);
end

function y = applyA(u, Nx, Ny, hx, hy, M1, K1, idx)
    % Sum-factorized application of global stiffness to vector u (full space).
    y = zeros(size(u));
    for ey = 1:Ny
        jy = (2*ey-1):(2*ey+1);
        for ex = 1:Nx
            ix = (2*ex-1):(2*ex+1);
            [II,JJ] = ndgrid(ix,jy); 
            Nloc = idx(II(:), JJ(:));
            U = reshape(u(Nloc), 3, 3);           % local values

            % (My ⊗ Kx) + (Ky ⊗ Mx) via vec identities:
            % (A⊗B)vec(U) = vec(B*U*A^T)
            termX = K1*U*M1.';       % K in x, M in y
            termY = M1*U*K1.';       % M in x, K in y
            rloc  = (hy/hx)*termX + (hx/hy)*termY;

            y(Nloc) = y(Nloc) + rloc(:);
        end
    end
end

