import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import splu

# Allen-Cahn ∂ξ/∂t = M·(κ·∇²ξ − h′(ξ))
# h(ξ) = ξ²(1 − ξ)² is the double well, and h′(ξ) = 2ξ(1 − ξ)(1 − 2ξ).
# ∇²ξ = ∂²ξ/∂x² + ∂²ξ/∂y² in 2D.
# Here: (I − dt·M·κ·∇²)·ξ_new = ξ_old − dt·M·h′(ξ_old)
N=64 #points along x
L=1.0 #domain length
M=1.0 #Mobility Coeff
kappa = 1e-3 #gradient energy coeff
steps = 3000
count = 1
r = .1  # smoothing parameter

x=np.linspace(0,L,N) #x coordinates, used to generate an array of evenly spaced numbers over a specified mathematical interval. Instead of defining the step size, you specify exactly how many elements you want in the array, and NumPy automatically calculates the required intervals.
dx=L/(N-1) #spacing between x coordinates
rng = np.random.default_rng(0) #create a random number generator with a fixed seed for reproducibility
X, Y = np.meshgrid(x, x) #create a meshgrid for 2D plotting
dist=np.sqrt((X-L/2)**2 + (Y-L/2)**2) #calculate the distance from the center of the domain
R0=0.35 #initial radius of the circle
xi = np.zeros((N, N)) #initialize the xi array with zeros
xi[dist<R0] = 1.0 #set the values of xi to 1
# xi = rng.standard_normal((N, N))*.02+0.5 #store the generated random variables in a variable
xi0=xi.copy()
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
plt.imshow(xi)
plt.show()
timeList = []
AreaList = []
while count <= steps:
        count += 1
        hp = 2*xi*(1-xi)*(1-2*xi)
        rhs = xi - dt*M*hp
        xi = solver.solve(rhs.ravel()).reshape(N, N)
        timeList.append(count*dt)
        AreaList.append(np.sum(xi)*dx**2)
        
plt.plot(timeList, AreaList)
plt.xlabel('Time')
plt.ylabel('Area')
plt.title('Area vs Time for Allen-Cahn Equation')
plt.show()
plt.imshow(xi)
plt.colorbar()
plt.show()

t = np.array(timeList)
A = np.array(AreaList)
mask = (t>10) & (t<45)
slope = np.polyfit(t[mask], A[mask], 1)
print(slope)
print(slope / -2*np.pi*M*kappa)


# A=np.eye(N)-dt*M*kappa*DivLap #semi-implicit matrix
# while count <= steps:
#         count += 1
#         hp=2*xi*(1-xi)*(1-2*xi)
#         rhs =  xi - dt*M*hp
#         xi = np.linalg.solve(A, rhs)
