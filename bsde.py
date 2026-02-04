# bsde.py
import torch
import torch.nn as nn
import torch.optim as optim


class ZNet(nn.Module):
    """
    Réseau profond unique pour approximer Z(t, S_t).
    Entrée : [t, S_1, ..., S_d, r, sigma, T, K, S0]   (dim + 1 + 5)
    Sortie : Z_t de dimension d
    """
    def __init__(self, dim: int, hidden_dim: int = 128, depth: int = 4):
        super().__init__()
        layers = []
        # Input: t (1) + S (dim) + r (1) + sigma (1) + T (1) + K (1) + S0 (1) = dim + 6
        input_dim = dim + 6

        # couche d'entrée
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())

        # couches cachées profondes
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # couche de sortie → Z (dim)
        layers.append(nn.Linear(hidden_dim, dim))

        self.net = nn.Sequential(*layers)

    def forward(
        self, 
        t: torch.Tensor, 
        S: torch.Tensor,
        r: torch.Tensor,
        sigma: torch.Tensor,
        T: torch.Tensor,
        K: torch.Tensor,
        S0: torch.Tensor
    ) -> torch.Tensor:
        """
        t : (batch,)
        S : (batch, dim)
        r, sigma, T, K, S0 : scalars or (batch,) tensors
        """
        batch_size = S.shape[0]
        
        # Ensure t is (batch, 1)
        if t.ndim == 1:
            t = t.unsqueeze(1)
        
        # Ensure all parameters are (batch, 1) for concatenation
        if r.ndim == 0:
            r = r.unsqueeze(0).unsqueeze(1).expand(batch_size, 1)
        elif r.ndim == 1:
            r = r.unsqueeze(1)
        
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0).unsqueeze(1).expand(batch_size, 1)
        elif sigma.ndim == 1:
            sigma = sigma.unsqueeze(1)
        
        if T.ndim == 0:
            T = T.unsqueeze(0).unsqueeze(1).expand(batch_size, 1)
        elif T.ndim == 1:
            T = T.unsqueeze(1)
        
        if K.ndim == 0:
            K = K.unsqueeze(0).unsqueeze(1).expand(batch_size, 1)
        elif K.ndim == 1:
            K = K.unsqueeze(1)
        
        if S0.ndim == 0:
            S0 = S0.unsqueeze(0).unsqueeze(1).expand(batch_size, 1)
        elif S0.ndim == 1:
            S0 = S0.unsqueeze(1)
        
        inp = torch.cat([t, S, r, sigma, T, K, S0], dim=1)
        return self.net(inp)


class DeepBSDE(nn.Module):
    """
    Deep BSDE pour Black-Scholes haute dimension avec ZNet.
    
    Mathematical context:
    - Y₀ represents the option price (premium) at time t=0
    - In the BSDE framework: dY_t = -r*Y_t*dt + Z_t*dW_t, with terminal condition Y_T = payoff(S_T)
    - The Deep BSDE method learns Y₀ by minimizing the loss: E[(Y_T - payoff(S_T))²]
    - When initial_price is provided:
      * "fixed" mode: Y₀ is set to the user-provided premium and remains constant (not trainable)
      * "trainable" mode: Y₀ is initialized to the user-provided premium but can be optimized
    """
    def __init__(
        self,
        dim: int,
        n_steps: int,
        T: float,
        r: float,
        sigma: float,
        S0: float,
        strike: float | None = None,
        hidden_dim: int = 128,
        depth: int = 4,
        option_type: str = "call",
        initial_price: float | None = None,
        mode: str = "trainable",
    ):
        super().__init__()
        self.dim = dim
        self.n_steps = n_steps
        self.T = T
        self.r = r
        self.sigma = sigma
        self.S0 = S0
        self.K = strike if strike is not None else S0
        self.dt = T / n_steps
        self.option_type = option_type.lower()
        
        # Handle initial_price and mode
        mode = mode.lower()
        if mode not in ["fixed", "trainable"]:
            raise ValueError("mode must be 'fixed' or 'trainable'")
        
        self.mode = mode
        initial_value = initial_price if initial_price is not None else 0.0
        
        # Ensure tensor is float32 for gradient computation
        if mode == "fixed":
            # Y₀ is fixed (not trainable) - use register_buffer
            self.register_buffer("Y0", torch.tensor(initial_value, dtype=torch.float32))
        else:  # trainable
            # Y₀ is trainable but initialized with initial_price
            self.Y0 = nn.Parameter(torch.tensor(initial_value, dtype=torch.float32))

        # Réseau profond Z(t,S)
        self.z_net = ZNet(dim=dim, hidden_dim=hidden_dim, depth=depth)

    # ------------------------------------------------------------
    # PAYOFF CALL ou PUT
    # ------------------------------------------------------------
    def payoff(self, S_T: torch.Tensor, option_type: str | None = None) -> torch.Tensor:
        min_ST = S_T.min(dim=1).values

        if option_type is None:
            option_type = self.option_type

        option_type = option_type.lower()

        if option_type == "call":
            return torch.clamp(min_ST - self.K, min=0.0)
        elif option_type == "put":
            return torch.clamp(self.K - min_ST, min=0.0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

    # ------------------------------------------------------------
    # SIMULATION
    # ------------------------------------------------------------
    def simulate_batch(
        self,
        batch_size: int,
        device: torch.device,
        option_type: str | None = None,
    ):
        if option_type is None:
            option_type = self.option_type

        dt = self.dt
        sqrt_dt = dt ** 0.5

        # S(0)
        S = torch.full((batch_size, self.dim), self.S0, device=device)

        # Y(0)
        Y = self.Y0.expand(batch_size)

        times = torch.linspace(0.0, self.T - dt, self.n_steps, device=device)
        
        # Convert parameters to tensors for ZNet
        r_tensor = torch.tensor(self.r, device=device)
        sigma_tensor = torch.tensor(self.sigma, device=device)
        T_tensor = torch.tensor(self.T, device=device)
        K_tensor = torch.tensor(self.K, device=device)
        S0_tensor = torch.tensor(self.S0, device=device)

        for t_n in times:
            dW = torch.randn(batch_size, self.dim, device=device) * sqrt_dt

            t_batch = torch.full((batch_size,), t_n, device=device)
            Z = self.z_net(
                t_batch, S, 
                r_tensor, sigma_tensor, T_tensor, K_tensor, S0_tensor
            )

            # GBM
            S = S + self.r * S * dt + self.sigma * S * dW

            # BSDE
            Y = Y - self.r * Y * dt + (Z * dW).sum(dim=1)

        payoff = self.payoff(S, option_type)
        return Y, payoff, S

    # ------------------------------------------------------------
    # ENTRAÎNEMENT + CALLBACK ASYNC
    # ------------------------------------------------------------
    def train_model(
        self,
        n_iterations: int = 3000,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: torch.device | None = None,
        option_type: str = "call",
        callback=None,
        verbose: bool = False,
    ) -> float:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.to(device)
        
        # In "fixed" mode, only optimize Z-net parameters (Y₀ is fixed)
        # In "trainable" mode, optimize all parameters including Y₀
        if self.mode == "fixed":
            # Only train Z-net, Y₀ is fixed
            optimizer = optim.Adam(self.z_net.parameters(), lr=lr)
        else:
            # Train both Y₀ and Z-net
            optimizer = optim.Adam(self.parameters(), lr=lr)

        option_type = option_type.lower()

        last_avg_stock = float(self.S0)

        for it in range(1, n_iterations + 1):
            optimizer.zero_grad()

            Y_T, payoff, S_final = self.simulate_batch(batch_size, device, option_type)
            loss = torch.mean((Y_T - payoff) ** 2)

            loss.backward()
            optimizer.step()

            price = float(self.Y0.detach().cpu().item())
            avg_stock = float(S_final.mean().detach().cpu().item())
            last_avg_stock = avg_stock

            # Callback (synchronous, will be handled by queue in main.py)
            if callback is not None:
                try:
                    callback(it, float(loss.item()), price, avg_stock)
                except:
                    pass

            if verbose and it % 100 == 0:
                print(f"[{it}/{n_iterations}] Loss={loss.item():.6f}, Price={price:.4f}")

        return float(self.Y0.detach().cpu().item()), last_avg_stock
