import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import splu

N=64 #points along x
L=1.0 #domain length
M=1.0 #Mobility Coeff
kappa = 1e-3 #gradient energy coeff
steps = 2000
count = 1
r = 0.1  # smoothing parameter

x=np.linspace(0,L,N) #x coordinates, used to generate an array of evenly spaced numbers over a specified mathematical interval. Instead of defining the step size, you specify exactly how many elements you want in the array, and NumPy automatically calculates the required intervals.
dx=L/(N-1) #spacing between x coordinates
rng = np.random.default_rng(0) #create a random number generator with a fixed seed for reproducibility
xi = rng.standard_normal((N, N))*.02+0.5 #store the generated random variables in a variable
# xi0=xi.copy()
dt = r * dx**2 / (M * kappa) 
# # NOTE TO SELF: a point moves by ξ_new = ξ + 2r·(average of its neighbors − ξ)
Lmat = np.zeros((N, N))
for i in range(1, N-1):
        Lmat[i, i-1] = 1.0
        Lmat[i, i] = -2.0
        Lmat[i, i+1] = 1.0
Lmat[0, 0] = -2.0
Lmat[0, 1] = 2.0
Lmat[-1, -1] = -2.0
Lmat[-1, -2] = 2.0
DivLap = Lmat / dx**2 # DivLap verified against lap: mismatch ~1e-12
D = sp.csr_matrix(DivLap)
I = sp.identity(N)
Lap2 = sp.kron(I, D) + sp.kron(D, I)

A2 = sp.identity(N*N) - dt*M*kappa*Lap2
solver = splu(A2.tocsc())
while count <= steps:
        count += 1
        hp = 2*xi*(1-xi)*(1-2*xi)
        rhs = xi - dt*M*hp
        xi = solver.solve(rhs.ravel()).reshape(N, N)

plt.imshow(xi)
plt.colorbar()
plt.show()


# A=np.eye(N)-dt*M*kappa*DivLap #semi-implicit matrix
# while count <= steps:
#         count += 1
#         hp=2*xi*(1-xi)*(1-2*xi)
#         rhs =  xi - dt*M*hp
#         xi = np.linalg.solve(A, rhs)
