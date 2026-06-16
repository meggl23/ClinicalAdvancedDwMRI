# Functions for DTI and related calculations
# Also includes Bessel function roots and noise generation

from scipy.special import jv, spherical_jn, j0
from scipy.optimize import bisect
import numpy as np

def random_diffusion_tensor(MD, FA):
    X = (3 * (FA**2) * (MD**2)) / (1.5 - FA**2)


    theta = np.random.uniform(0, 2*np.pi)
    a = np.sqrt(X/6) * np.cos(theta)
    b = np.sqrt(X/2) * np.sin(theta)


    l1 = MD + a + b
    l2 = MD + a - b
    l3 = MD - 2*a
    lambdas = np.array([l1, l2, l3])


    if np.any(lambdas <= 0):
        return random_diffusion_tensor(MD, FA)


    M = np.random.randn(3, 3)
    Q, R = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1  # fix orientation to ensure det=+1


    D = Q @ np.diag(lambdas) @ Q.T
    return D

def ComputeDTI(params):
    L = fill_lower_diag(params)
    
    np.fill_diagonal(L, np.abs(np.diagonal(L)))

    A = L @ L.T
    return A

def fill_lower_diag(a):
    b = [a[0],a[3],a[1],a[4],a[5],a[2]]
    n = 3
    mask = np.tri(n,dtype=bool) 
    out = np.zeros((n,n),dtype=float)
    out[mask] = b
    return out

def ForceLowFA(dt):
    # Modify the matrix to ensure low FA (more isotropic)
    eigenvalues, eigenvectors = np.linalg.eigh(dt)
    
    # Make the eigenvalues more similar to enforce low FA
    mean_eigenvalue = np.mean(eigenvalues)

    adjusted_eigenvalues = np.clip(eigenvalues, mean_eigenvalue * np.random.rand(), mean_eigenvalue * 1.0)
    
    # Reconstruct the matrix with the adjusted eigenvalues
    dt_low_fa = eigenvectors @ np.diag(adjusted_eigenvalues) @ eigenvectors.T
    
    return dt_low_fa

def Par_frac(i,j,Mat):
    MD = np.linalg.eigh(vals_to_mat(Mat[i,j]))[0].mean()

    FA = FracAni(np.linalg.eigh(vals_to_mat(Mat[i,j]))[0],MD)
    return i, j, [FA,MD]

def vals_to_mat(dt):
    DTI = np.zeros((3,3))
    DTI[0,0] = dt[0]
    DTI[0,1],DTI[1,0] =  dt[1],dt[1]
    DTI[1,1] =  dt[2]
    DTI[0,2],DTI[2,0] =  dt[3],dt[3]
    DTI[1,2],DTI[2,1] =  dt[4],dt[4]
    DTI[2,2] =  dt[5]
    return DTI

def mat_to_vals(DTI):
    dt = np.zeros(6)
    dt[0] = DTI[0,0]
    dt[1] = DTI[0,1]
    dt[2] = DTI[1,1]
    dt[3] = DTI[0,2]
    dt[4] = DTI[1,2]
    dt[5] = DTI[2,2]
    return dt

def FracAni(evals,MD):
    numerator = np.sqrt(3 * np.sum((evals - MD) ** 2))
    denominator = np.sqrt(2) * np.sqrt(np.sum(evals ** 2))
    
    return numerator / denominator

# cylindrical diffusion
def j1_derivative(x):
    """Derivative of J1(x) using the identity: J1'(x) = 0.5 * (J0(x) - J2(x))."""
    return 0.5 * (j0(x) - j2(x))

def j2(x):
    """Bessel function J_2(x)."""
    return jv(2, x)

def j1prime_zeros(n, x_max=100, step=0.1):
    """
    Find the first n positive roots of J1'(x) by scanning from x=0 to x_max.
    
    Parameters
    ----------
    n     : int
        Number of roots to find
    x_max : float
        Maximum x to search
    step  : float
        Step size for scanning sign changes
    
    Returns
    -------
    zeros : list of float
        List of the first n roots (x > 0) of J1'(x).
    """
    zeros = []
    x_vals = np.arange(0.0, x_max, step)
    
    f_prev = j1_derivative(x_vals[0])
    for i in range(1, len(x_vals)):
        f_curr = j1_derivative(x_vals[i])
        # Check for a sign change in [x_vals[i-1], x_vals[i]]
        if f_prev * f_curr < 0:
            root = bisect(j1_derivative, x_vals[i-1], x_vals[i])
            zeros.append(root)
            if len(zeros) == n:
                break
        f_prev = f_curr
    
    return zeros

n_roots = 100
Bessel_roots = np.array(j1prime_zeros(n_roots, x_max=10e6, step=0.01))
Bessel = True

# spherical diffusion
def spherical_jn_derivative(n, x):
    """
    Derivative of the spherical Bessel function j_n(x).
    scipy provides this directly with derivative=True.
    """
    return spherical_jn(n, x, derivative=True)

def j1prime_zeros_spherical(n, x_max=100, step=0.1):
    """
    Find the first n positive roots of the derivative of spherical j1(x).
    
    Parameters
    ----------
    n     : int
        Number of roots to find
    x_max : float
        Maximum x to search
    step  : float
        Step size for scanning sign changes
    
    Returns
    -------
    zeros : list of float
        List of the first n roots (x > 0) of j1'(x).
    """
    zeros = []
    x_vals = np.arange(0.01, x_max, step)  # Start from small positive value to avoid division by zero
    
    f_prev = spherical_jn_derivative(1, x_vals[0])
    for i in range(1, len(x_vals)):
        f_curr = spherical_jn_derivative(1, x_vals[i])
        if f_prev * f_curr < 0:
            root = bisect(lambda x: spherical_jn_derivative(1, x), x_vals[i-1], x_vals[i])
            zeros.append(root)
            if len(zeros) == n:
                break
        f_prev = f_curr
    
    return zeros

sph_bessel_roots = np.array(j1prime_zeros_spherical(n_roots, x_max=10e6, step=0.01))
Bessel = True

def SpherAng(v_in):

    if v_in[2] < 0:
        v_in = -v_in  # Flip the vector to the top hemisphere

    x, y, z = v_in
    r = np.linalg.norm(v_in)
    if r == 0:
        # Degenerate vector, define angles however you like:
        return 0.0, 0.0
    
    # Polar angle in [0, pi]
    theta = np.arccos(z / r)
    
    # Azimuthal angle in (-pi, pi]
    phi = np.arctan2(y, x)
        
    return theta,phi

# Noise generation
def GenRicciNoise(signal,S0,snr):

    size = signal.shape
    sigma = S0 / snr
    noise1 = np.random.normal(0, sigma, size=size)
    noise2 = np.random.normal(0, sigma, size=size)

    return np.sqrt((signal+noise1) ** 2 + noise2 ** 2)

def AddNoise(signal,S0,snr):
    
    return GenRicciNoise(signal,S0,snr)

def cart_to_spherical(xyz):
    """
    Convierte vectores cartesianos (N×3) a coordenadas esféricas (r, theta, phi).
    """
    x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]
    r = np.linalg.norm(xyz, axis=1)
    theta = np.arccos(np.clip(z / r, -1, 1))   # ángulo polar [0, π]
    phi = np.arctan2(y, x)                     # ángulo azimutal [-π, π]
    phi = np.mod(phi, 2*np.pi)                 # llevar a [0, 2π)
    return r, theta, phi


def init_sphere_bins(vectores, bins_theta, bins_phi):
    """
    Precalcula bordes y centros de bins en la esfera.
    Devuelve bordes, centros, vectores unitarios de cada bin.
    """  
    theta_edges = np.linspace(0, np.pi, bins_theta+1)
    phi_edges   = np.linspace(0, 2*np.pi, bins_phi+1)

    # centros
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    phi_centers   = 0.5 * (phi_edges[:-1] + phi_edges[1:])

    # grid de centros
    Theta, Phi = np.meshgrid(theta_centers, phi_centers, indexing="ij")

    centers_bins = np.column_stack((
        np.sin(Theta.ravel()) * np.cos(Phi.ravel()),
        np.sin(Theta.ravel()) * np.sin(Phi.ravel()),
        np.cos(Theta.ravel())
    ))

    return theta_edges, phi_edges, centers_bins


def sample_watson_3d_vec(v_unit, k, n_samples=150, oversample=5, rng=None):
    """
    Vectorizado: genera n_samples de vectores unitarios según Watson 3D.
    oversample: cuántos candidatos generar por cada muestra (para aumentar la aceptación).
    rng: generador de números aleatorios opcional.
    """
    if rng is None:
        rng = np.random.default_rng()

    v_unit = np.asarray(v_unit, dtype=float)
    v_unit /= np.linalg.norm(v_unit)

    # Generamos muchos candidatos de golpe
    n_candidates = n_samples * oversample
    samples = rng.normal(size=(n_candidates, 3))
    samples /= np.linalg.norm(samples, axis=1)[:, None]

    # Probabilidades de aceptación (Watson)
    dot = samples @ v_unit
    probs = np.exp(k * (dot**2) - k)

    # Aceptación vectorizada
    accepted_mask = rng.random(n_candidates) < probs
    accepted = samples[accepted_mask]

    # Si no hay suficientes, recursivamente generamos más
    n_missing = n_samples - len(accepted)
    if n_missing > 0:
        extra = sample_watson_3d_vec(v_unit, k, n_missing, oversample, rng)
        accepted = np.vstack([accepted, extra])

    return accepted[:n_samples]