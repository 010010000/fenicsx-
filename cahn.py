import dolfinx
import dolfinx.fem.petsc
import ufl
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import matplotlib.pyplot as plt
from ufl import FiniteElement, MixedElement, TrialFunction, TestFunction, split, grad, inner, dx

def solve_cahn_hilliard_tumor_model():
    """
    Solve the Cahn-Hilliard tumor growth model using FEniCSx
    
    We use a mixed formulation to handle the fourth-order PDE:
    w = -Δφ + F'(φ) - χσ  (auxiliary variable)
    ∂φ/∂t - Δw = P(φ)(σ + χ(1-φ) - w) + f(x,t)
    ∂σ/∂t - Δσ + σ = -χΔφ + 1
    
    For simplicity, we solve the case δ = 0 (P(φ) = 0).
    """
    
    # Parameters
    chi = 0.1          # Chemotaxis parameter
    epsilon = 0.01     # Interface width parameter
    T = 0.5            # Final time (reduced for stability)
    dt = 0.001         # Time step (smaller for stability)
    num_steps = int(T / dt)
    
    # Create mesh (2D square domain)
    nx, ny = 32, 32  # Reduced mesh size for faster computation
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, nx, ny)
    
    # Define function spaces using proper FEniCSx syntax
    # We use P1 elements for all variables for simplicity and stability
    P1 = ufl.FiniteElement("Lagrange", mesh.ufl_cell(), 1)
    
    # Mixed function space for (φ, w, σ) where w is auxiliary variable
    mixed_element = ufl.MixedElement([P1, P1, P1])
    V = dolfinx.fem.FunctionSpace(mesh, mixed_element)
    
    # Define trial and test functions
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    phi, w, sigma = ufl.split(u)
    v_phi, v_w, v_sigma = ufl.split(v)
    
    # Define functions for current and previous time steps
    u_n = dolfinx.fem.Function(V)  # Previous time step
    u_new = dolfinx.fem.Function(V)  # Current time step
    phi_n, w_n, sigma_n = ufl.split(u_n)
    
    # Initial conditions
    def initial_phi(x):
        # Small random perturbation around 0.5
        np.random.seed(42)  # For reproducibility
        perturbation = 0.01 * (np.random.random(x.shape[1]) - 0.5)
        return 0.5 + perturbation
    
    def initial_w(x):
        # Initialize auxiliary variable to zero
        return np.zeros(x.shape[1])
    
    def initial_sigma(x):
        # Uniform initial nutrient concentration
        return np.full(x.shape[1], 1.0)
    
    # Set initial conditions
    u_n.sub(0).interpolate(initial_phi)
    u_n.sub(1).interpolate(initial_w)
    u_n.sub(2).interpolate(initial_sigma)
    
    # Define the double-well potential F(φ) = (1/4ε²)φ²(φ-1)²
    # F'(φ) = (1/ε²)φ(φ-1)(φ-0.5)
    def F_prime(phi):
        return (1.0/epsilon**2) * phi * (phi - 1.0) * (phi - 0.5)
    
    # Mixed weak formulation
    # Equation 1: w = -Δφ + F'(φ) - χσ
    F1 = (w * v_w * ufl.dx + 
          ufl.inner(ufl.grad(phi), ufl.grad(v_w)) * ufl.dx -
          F_prime(phi) * v_w * ufl.dx + 
          chi * sigma * v_w * ufl.dx)
    
    # Equation 2: ∂φ/∂t - Δw = 0 (simplified case)
    F2 = ((phi - phi_n) / dt * v_phi * ufl.dx +
          ufl.inner(ufl.grad(w), ufl.grad(v_phi)) * ufl.dx)
    
    # Equation 3: ∂σ/∂t - Δσ + σ = -χΔφ + 1
    F3 = ((sigma - sigma_n) / dt * v_sigma * ufl.dx +
          ufl.inner(ufl.grad(sigma), ufl.grad(v_sigma)) * ufl.dx +
          sigma * v_sigma * ufl.dx +
          chi * ufl.inner(ufl.grad(phi), ufl.grad(v_sigma)) * ufl.dx -
          1.0 * v_sigma * ufl.dx)
    
    # Combined weak form
    F = F1 + F2 + F3
    
    # Compute Jacobian
    J = ufl.derivative(F, u)
    
    # Create nonlinear problem
    problem = dolfinx.fem.petsc.NonlinearProblem(F, u_new, J=J)
    solver = dolfinx.nls.petsc.NewtonSolver(MPI.COMM_WORLD, problem)
    
    # Solver parameters
    solver.rtol = 1e-6
    solver.atol = 1e-8
    solver.convergence_criterion = "incremental"
    solver.max_it = 20
    
    # Storage for results
    phi_values = []
    sigma_values = []
    times = []
    
    # Time-stepping loop
    t = 0.0
    print(f"Starting time integration with {num_steps} steps...")
    
    for i in range(num_steps):
        t += dt
        
        if i % 50 == 0:  # Print progress every 50 steps
            print(f"Time step {i+1}/{num_steps}, t = {t:.4f}")
        
        # Solve nonlinear system
        try:
            n_iter, converged = solver.solve(u_new)
            if not converged:
                print(f"Warning: Newton solver did not converge at t = {t}")
                break
        except Exception as e:
            print(f"Solver failed at t = {t}: {e}")
            break
        
        # Update solution
        u_n.x.array[:] = u_new.x.array[:]
        
        # Store results (every 50th time step to save memory)
        if i % 50 == 0:
            phi_values.append(u_new.sub(0).x.array.copy())
            sigma_values.append(u_new.sub(2).x.array.copy())
            times.append(t)
    
    return mesh, V, phi_values, sigma_values, times

def visualize_results(mesh, V, phi_values, sigma_values, times):
    """
    Visualize the evolution of φ and σ over time using matplotlib
    """
    # Get mesh coordinates
    gdim = mesh.geometry.dim
    points = mesh.geometry.x[:, :gdim]
    
    # Create triangulation for plotting
    from matplotlib.tri import Triangulation
    cells = mesh.topology.connectivity(mesh.topology.dim, 0).array
    cells = cells.reshape(-1, 3)  # Assuming triangular mesh
    triang = Triangulation(points[:, 0], points[:, 1], cells)
    
    # Plot evolution
    n_plots = min(6, len(times))  # Show at most 6 time snapshots
    fig, axes = plt.subplots(2, n_plots, figsize=(15, 8))
    
    if n_plots == 1:
        axes = axes.reshape(-1, 1)
    
    indices = np.linspace(0, len(times)-1, n_plots, dtype=int)
    
    for j, i in enumerate(indices):
        t = times[i]
        
        # Plot φ (tumor phase)
        im1 = axes[0, j].tricontourf(triang, phi_values[i], levels=20, cmap='RdYlBu_r')
        axes[0, j].set_title(f'φ (tumor) at t = {t:.3f}')
        axes[0, j].set_aspect('equal')
        axes[0, j].axis('off')
        
        # Plot σ (nutrient)
        im2 = axes[1, j].tricontourf(triang, sigma_values[i], levels=20, cmap='viridis')
        axes[1, j].set_title(f'σ (nutrient) at t = {t:.3f}')
        axes[1, j].set_aspect('equal')
        axes[1, j].axis('off')
    
    # Add colorbars
    plt.colorbar(im1, ax=axes[0, :], shrink=0.6, location='right')
    plt.colorbar(im2, ax=axes[1, :], shrink=0.6, location='right')
    
    plt.tight_layout()
    plt.savefig('cahn_hilliard_evolution.png', dpi=300, bbox_inches='tight')
    plt.show()

def compute_energy(mesh, phi_values):
    """
    Compute the total free energy of the system
    """
    energies = []
    
    # Create function space for phi
    P1 = ufl.FiniteElement("Lagrange", mesh.ufl_cell(), 1)
    V_phi = dolfinx.fem.FunctionSpace(mesh, P1)
    
    epsilon = 0.01  # Interface width parameter
    
    for phi_array in phi_values:
        # Create function from array
        phi_func = dolfinx.fem.Function(V_phi)
        phi_func.x.array[:] = phi_array
        
        # Compute energy: E = ∫(ε²/2|∇φ|² + 1/(4ε²)φ²(φ-1)²)dx
        energy_form = dolfinx.fem.form(
            epsilon**2 / 2.0 * ufl.inner(ufl.grad(phi_func), ufl.grad(phi_func)) * ufl.dx +
            1.0 / (4.0 * epsilon**2) * phi_func**2 * (phi_func - 1)**2 * ufl.dx
        )
        energy = dolfinx.fem.assemble_scalar(energy_form)
        energies.append(energy)
    
    return energies

def analyze_mass_conservation(phi_values, sigma_values, mesh):
    """
    Analyze mass conservation properties
    """
    # Create function spaces
    P1 = ufl.FiniteElement("Lagrange", mesh.ufl_cell(), 1)
    V = dolfinx.fem.FunctionSpace(mesh, P1)
    
    phi_masses = []
    sigma_masses = []
    
    for phi_array, sigma_array in zip(phi_values, sigma_values):
        # Compute total mass of φ
        phi_func = dolfinx.fem.Function(V)
        phi_func.x.array[:] = phi_array
        phi_mass = dolfinx.fem.assemble_scalar(dolfinx.fem.form(phi_func * ufl.dx))
        phi_masses.append(phi_mass)
        
        # Compute total mass of σ
        sigma_func = dolfinx.fem.Function(V)
        sigma_func.x.array[:] = sigma_array
        sigma_mass = dolfinx.fem.assemble_scalar(dolfinx.fem.form(sigma_func * ufl.dx))
        sigma_masses.append(sigma_mass)
    
    return phi_masses, sigma_masses

def main():
    """
    Main function to run the Cahn-Hilliard tumor growth simulation
    """
    print("Starting Cahn-Hilliard tumor growth simulation...")
    print("Using mixed formulation with auxiliary variable approach")
    
    # Solve the system
    mesh, V, phi_values, sigma_values, times = solve_cahn_hilliard_tumor_model()
    
    print(f"Simulation completed successfully!")
    print(f"Generated {len(times)} time snapshots.")
    
    # Visualize results
    try:
        visualize_results(mesh, V, phi_values, sigma_values, times)
        print("Results visualized and saved as 'cahn_hilliard_evolution.png'")
    except Exception as e:
        print(f"Visualization failed: {e}")
    
    # Compute and plot energy evolution
    try:
        energies = compute_energy(mesh, phi_values)
        
        plt.figure(figsize=(10, 6))
        plt.plot(times, energies, 'b-', linewidth=2, marker='o')
        plt.xlabel('Time')
        plt.ylabel('Free Energy')
        plt.title('Evolution of Free Energy')
        plt.grid(True, alpha=0.3)
        plt.savefig('energy_evolution.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Energy evolution saved as 'energy_evolution.png'")
    except Exception as e:
        print(f"Energy computation failed: {e}")
    
    # Analyze mass conservation
    try:
        phi_masses, sigma_masses = analyze_mass_conservation(phi_values, sigma_values, mesh)
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(times, phi_masses, 'r-', linewidth=2)
        plt.xlabel('Time')
        plt.ylabel('Total φ mass')
        plt.title('Tumor Phase Mass Conservation')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(times, sigma_masses, 'g-', linewidth=2)
        plt.xlabel('Time')
        plt.ylabel('Total σ mass')
        plt.title('Nutrient Mass Evolution')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('mass_conservation.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Mass conservation analysis saved as 'mass_conservation.png'")
    except Exception as e:
        print(f"Mass conservation analysis failed: {e}")
    
    # Print some statistics
    print(f"\nSimulation Statistics:")
    print(f"Final time: {times[-1]:.4f}")
    print(f"Number of time snapshots: {len(times)}")
    print(f"φ range: [{min([min(phi) for phi in phi_values]):.4f}, {max([max(phi) for phi in phi_values]):.4f}]")
    print(f"σ range: [{min([min(sigma) for sigma in sigma_values]):.4f}, {max([max(sigma) for sigma in sigma_values]):.4f}]")
    
    return mesh, V, phi_values, sigma_values, times

if __name__ == "__main__":
    # Run the simulation
    mesh, V, phi_values, sigma_values, times = main()