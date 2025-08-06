from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
from dolfinx import mesh, fem
import ufl

# 1. إنشاء شبكة مربعة
domain = mesh.create_unit_square(MPI.COMM_WORLD, 10, 10)

# 2. فضاء الدوال
V = fem.functionspace(domain, ("CG", 1))

# 3. طباعة معلومات الشبكة
print(f"📐 عدد النقاط في الشبكة: {domain.geometry.x.shape[0]}")
print(f"🔢 عدد درجات الحرية: {V.dofmap.index_map.size_local}")

# 4. تعريف دالة ابتدائية phi = 0
phi = fem.Function(V)
with phi.vector.localForm() as loc:
    loc.set(0)

# 5. تعريف شرط الحدود: u = 0 على الحواف
def boundary(x):
    return np.full(x.shape[1], True)

bc = fem.dirichletbc(phi, fem.locate_dofs_geometrical(V, boundary))

# 6. طباعة أول 5 قيم من phi
phi_vals = phi.vector.array[:5]
print(f"🧪 أول 5 قيم من phi: {phi_vals}")
