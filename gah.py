import numpy as np
import dolfinx
from dolfinx import fem, mesh, io
from mpi4py import MPI
import ufl
from petsc4py import PETSc

# Paramètres
T = 1.0
num_steps = 50
dt = T / num_steps
chi = 1.0

# Maillage
domain = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
element = ufl.FiniteElement("CG", domain.ufl_cell(), 1)
V = fem.FunctionSpace(domain, element)

# Fonctions
phi = fem.Function(V)
sigma = fem.Function(V)
mu = fem.Function(V)

phi_n = fem.Function(V)
sigma_n = fem.Function(V)

# Conditions initiales
with phi_n.vector.localForm() as loc:
    loc.set(0.1)
with sigma_n.vector.localForm() as loc:
    loc.set(0.0)

phi.x.array[:] = phi_n.x.array[:]
sigma.x.array[:] = sigma_n.x.array[:]

# Test functions
v = ufl.TestFunction(V)
w = ufl.TestFunction(V)

# Potentiel double puits
def F_prime(phi):
    return phi * (phi - 1) * (2*phi - 1)

# Forme faible
mu_expr = -ufl.div(ufl.grad(phi)) + F_prime(phi)
F1 = (phi - phi_n)/dt * v * ufl.dx + ufl.dot(ufl.grad(mu_expr), ufl.grad(v)) * ufl.dx + chi * ufl.dot(ufl.grad(sigma), ufl.grad(v)) * ufl.dx
F2 = (sigma - sigma_n)/dt * w * ufl.dx + ufl.dot(ufl.grad(sigma), ufl.grad(w)) * ufl.dx + sigma * w * ufl.dx + chi * ufl.dot(ufl.grad(phi), ufl.grad(w)) * ufl.dx - w * ufl.dx

# Problèmes
problem1 = fem.petsc.NonlinearProblem(F1, phi)
solver1 = fem.petsc.NewtonSolver(MPI.COMM_WORLD, problem1)

problem2 = fem.petsc.NonlinearProblem(F2, sigma)
solver2 = fem.petsc.NewtonSolver(MPI.COMM_WORLD, problem2)

# Boucle en temps
for n in range(num_steps):
    solver1.solve(phi)
    solver2.solve(sigma)
    phi_n.x.array[:] = phi.x.array[:]
    sigma_n.x.array[:] = sigma.x.array[:]

# Export VTK
with io.VTXWriter(domain.comm, "phi.vtu", [phi], engine="xdmf") as writer:
    writer.write(0.0)
with io.VTXWriter(domain.comm, "sigma.vtu", [sigma], engine="xdmf") as writer:
    writer.write(0.0)
