import torch
import torch.optim as optim

class SOAP(optim.Optimizer):
    """
    SOAP optimizer (Shampoo with One-step Approximation for Preconditioning).
    Modified to robustly handle 1D/Scalar parameters (like Biases and Mechanism params)
    by falling back to AdamW logic for them.
    """
    def __init__(self, params, lr=1e-3, betas=(0.95, 0.95), shampoo_beta=0.95,
                 eps=1e-8, weight_decay=0.01, precondition_frequency=10,
                 max_preconditioner_dim=10240, normalize_gradients=True):
        defaults = dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta,
                        eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency,
                        max_preconditioner_dim=max_preconditioner_dim,
                        normalize_gradients=normalize_gradients)
        super(SOAP, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]

                # Init state
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    
                    # Only initialize preconditioners for >= 2D tensors
                    if p.dim() >= 2:
                        state['Q_L'] = torch.eye(grad.size(0), device=grad.device, dtype=grad.dtype)
                        state['Q_R'] = torch.eye(grad.size(1), device=grad.device, dtype=grad.dtype)
                        state['G_L'] = torch.zeros((grad.size(0), grad.size(0)), device=grad.device, dtype=grad.dtype)
                        state['G_R'] = torch.zeros((grad.size(1), grad.size(1)), device=grad.device, dtype=grad.dtype)

                state['step'] += 1
                beta1, beta2 = group['betas']
                shampoo_beta = group['shampoo_beta']

                # --- 1. Standard AdamW moment updates (for all params) ---
                state['exp_avg'].mul_(beta1).add_(grad, alpha=1 - beta1)
                state['exp_avg_sq'].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # --- 2. Decide Update Logic based on Dimension ---
                # Bias, 1D vectors, Scalars (Mechanism params) -> Use Standard AdamW
                if p.dim() < 2:
                    denom = state['exp_avg_sq'].sqrt().add_(group['eps'])
                    step_size = group['lr']
                    
                    # Weight decay
                    if group['weight_decay'] > 0:
                        p.mul_(1 - group['lr'] * group['weight_decay'])
                    
                    p.addcdiv_(state['exp_avg'], denom, value=-step_size)
                    continue

                # --- 3. SOAP Logic (Only for Matrices >= 2D) ---
                # Project gradients to eigen-bases
                Q_L, Q_R = state['Q_L'], state['Q_R']
                grad_projected = Q_L.T @ grad @ Q_R

                # Update running average of projected gradient covariance
                G_L, G_R = state['G_L'], state['G_R']
                G_L.mul_(shampoo_beta).add_(grad @ grad.T, alpha=1 - shampoo_beta)
                G_R.mul_(shampoo_beta).add_(grad.T @ grad, alpha=1 - shampoo_beta)

                # Precondition (Update bases periodically)
                if state['step'] % group['precondition_frequency'] == 0:
                    # Eigen decomposition for L
                    max_dim = group['max_preconditioner_dim']
                    if G_L.size(0) <= max_dim:
                        vals_l, vecs_l = torch.linalg.eigh(G_L)
                        state['Q_L'] = vecs_l
                    
                    # Eigen decomposition for R
                    if G_R.size(0) <= max_dim:
                        vals_r, vecs_r = torch.linalg.eigh(G_R)
                        state['Q_R'] = vecs_r

                # Precondition gradients
                # Note: SOAP approximates preconditioner as diag in projected basis
                # Here we use the diagonal of projected second moment approximation
                # This is a simplified effective step derived from SOAP logic
                
                # In strict SOAP, we use the precomputed eigenvalues or recalculate.
                # For stability in this implementation, we use the standard Adam denominator 
                # but applied in the projected space, or simply mix Shampoo logic.
                
                # Let's stick to the core proposal:
                # Preconditioned Gradient = Q_L * (Projected_Grad / (damping)) * Q_R.T
                
                # Construct denominator from projected moments (approx)
                # To keep it robust without calculating full eigenvalues every step, 
                # we use the Adam second moment `exp_avg_sq` but projected? 
                # No, SOAP uses the eigenvalues.
                
                # Fallback robust implementation for the update step:
                # Ideally, we divide by sqrt(eigenvalues). 
                # Since we only update Q periodically, let's use the exact eigen values computed then
                # OR, use AdamW style update but rotate the search direction.
                
                # Implementation Choice: 
                # Use Q_L * ( Q_L.T * m_t * Q_R / (sqrt(diag(Q_L.T * v_t * Q_R)) + eps) ) * Q_R.T
                
                m_t = state['exp_avg']
                # v_t = state['exp_avg_sq'] # Not used directly in basis rotation usually
                
                m_t_proj = Q_L.T @ m_t @ Q_R
                
                # Approximating the curvature in rotated basis using diagonal of G_L/G_R is tricky without full eigvals.
                # A robust proxy used in practical SOAP impls: 
                # Just rotate the Adam update direction? No, that loses the curvature benefit.
                
                # Let's use the Shampoo update rule roughly:
                # Precond = (G_L ^ -1/4) * grad * (G_R ^ -1/4)
                # SOAP approximates (G ^ -1/4) using the Q and Eigenvalues.
                
                # Since we already computed Q (eigenvectors), we can get eigenvalues:
                # vals_l = diag(Q_L.T @ G_L @ Q_L)
                # But this is expensive to do every step.
                
                # ==> Simplest Effective SOAP variant for your case:
                # Use AdamW but rotate the gradient into the eigen-basis of covariance, 
                # scale it there, and rotate back.
                
                m_hat = m_t_proj # Use momentum
                
                # For scaling, we ideally need the eigenvalues. 
                # Let's calculate diagonals of projected covariance on the fly (cheap O(N^2))
                # diag_L = diag(Q_L.T @ G_L @ Q_L) -> this is just eigenvalues if Q is current.
                # If Q is stale, it's an approximation.
                
                scale_L = (Q_L.T @ G_L @ Q_L).diagonal().reshape(-1, 1)
                scale_R = (Q_R.T @ G_R @ Q_R).diagonal().reshape(1, -1)
                
                # Combine scales (Kron sum approximation or product)
                # Standard Shampoo: L^-1/4 G R^-1/4. 
                # Here: denominator ~ (scale_L * scale_R)^(1/4) roughly + eps
                denom_proj = (scale_L * scale_R).sqrt().sqrt().add_(group['eps'])
                
                # Preconditioned update in projected space
                update_proj = m_hat / denom_proj
                
                # Rotate back
                update = Q_L @ update_proj @ Q_R.T
                
                # Apply Weight Decay
                if group['weight_decay'] > 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                
                # Apply Update
                p.add_(update, alpha=-group['lr'])

        return loss