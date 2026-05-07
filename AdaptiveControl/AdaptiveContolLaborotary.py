# -*- coding: utf-8 -*-
"""

Created on Tue Apr 21 09:51:10 2026
=============================================================================
ЛАБОРАТОРНАЯ РАБОТА: АДАПТИВНОЕ УПРАВЛЕНИЕ БОКОВЫМ ДВИЖЕНИЕМ
ЛЕТАТЕЛЬНОГО АППАРАТА

Задачи:
  1. Модель бокового движения ЛА (рыскание + крен, без спирали)
  2. Адаптивный регулятор MIT-правило
  3. MRAC по выходу (Output MRAC)
  4. MRAC по входу/состоянию (State MRAC)
  5. Идентификация характеристик градиентный метод + LQR
  6. Идентификация характеристик МНК + LQR
  7. Идентификация характеристик РМНК + LQR
=============================================================================
@author: Rim Maratovich Murzagalin
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov
from numpy.linalg import matrix_rank, eigvals, solve, pinv
import warnings
warnings.filterwarnings('ignore')
import os as os

plt.rcParams.update({
    'font.family':   'DejaVu Sans',
    'font.size':     11,
    'axes.titlesize':13,
    'axes.labelsize':11,
    'axes.grid':     True,
    'axes.axisbelow':True,
    'grid.alpha':    0.35,
    'grid.linestyle':'--',
    'lines.linewidth':1.8,
    'legend.fontsize':9,
    'figure.dpi':    110,
})

C_ = {
    'none':  '#000000',
    'mit':   '#1565C0',
    'mracy': '#00695C',
    'mracx': '#ED7E42',
    'mracu': '#D6351C',
    'ref':   '#28E30B',
}

# =============================================================================
# 1. МОДЕЛЬ ЛА
# =============================================================================
class Aircraft:
    """
    Линейная модель бокового движения ЛА.
    Состояние: x = [beta, wx, wy, phi]
      beta - угол скольжения [рад] 
      wx    - угловая скорость крена [рад/с] *
      wy    - угловая скорость рыскания [рад/с]
      phi  - угол крена [рад] *
    Управление: u = [delta_a *, delta_r]  (элерон, руль направления)
    """
    def __init__(self, scale=1.0):
        g_V0 = 9.81 / 220.0
        # Аэродинамические производные (типовой транспортный ЛА, V0=220 м/с)
        Yb=-0.17; Lp=-3.08; Nr=-0.52
        Lb=-1.44; Np=-0.035; Lr=0.67
        Nb=0.43;  Yr=0.0;   Yp=0.0
        Lda=2.30; Ldr=0.10
        Nda=-0.018; Ndr=-0.31
        Yda=0.0; Ydr=0 #0.10

        s = scale
        #self.A = np.array([
        #    [Yb,     Yp,  Yr-1.0, -g_V0],
        #    [s*Lb, s*Lp, s*Lr,    0.0  ],
        #    [s*Nb, s*Np, s*Nr,    0.0  ],
        #    [0.0,   1.0,  0.0,    0.0  ],
        #])
        self.A = np.array([
            [Yb, Yr-1.0],
            [s*Nb, s*Nr,],
        ])
        #self.B = np.array([
        #    [Yda,    Ydr   ],
        #    [s*Lda, s*Ldr  ],
        #    [s*Nda, s*Ndr  ],
        #    [0.0,   0.0    ],
        #])
        self.B = np.array([
            [Ydr   ],
            [s*Ndr  ],
        ])
    
        self.n = 2 
        self.m = 1
        # Желаемые полюса для STR (= собственные числа A_m)
        self.DESIRED_POLES = np.array([-1.2, -1.0])
        
    def step_rk4(self, x, u, dt):
        f = lambda xv: self.A @ xv + self.B @ u
        k1 = f(x)
        k2 = f(x + dt/2*k1)
        k3 = f(x + dt/2*k2)
        k4 = f(x + dt*k3)
        return x + dt/6*(k1+2*k2+2*k3+k4)
    
    def step_rk1(self, x, u, dt):
        f = lambda xv: self.A @ xv + self.B @ u
        return x + dt*f(x)

    def info(self):
        ev = np.linalg.eigvals(self.A)
        print("="*60)
        print("  МОДЕЛЬ БОКОВОГО ДВИЖЕНИЯ ЛА  (n=2, m=1)")
        print("  Состояние: [β, wy]")
        print("  Управление: [δr (руль направл.)]")
        print("  Собственные значения A:")
        for e in sorted(ev, key=lambda z: z.real):
            tag = "✓ уст." if e.real < 0 else "✗ НЕУСТ."
            im = f"{e.imag:+.4f}j" if abs(e.imag)>1e-8 else ""
            print(f"    λ = {e.real:+.4f}{im}  {tag}")
        print("="*60)

def make_reference_model(ac):
    """Строим Am, Bm через LQR на номинальном объекте."""
    #Q = np.diag([10., 5., 5., 20.])
    Q = np.diag([10., 5.])
    R = np.eye(2) * 0.5
    try:
        P  = solve_continuous_are(ac.A, ac.B, Q, R)
        K  = np.linalg.solve(R, ac.B.T @ P)
        Am = ac.A - ac.B @ K
    except Exception:
        #Am = np.diag([-1.2, -2.0, -1.0, -1.0])
        Am = np.diag([-1.2, -1.0])
    Bm = ac.B.copy()
    ev = np.linalg.eigvals(Am)
    assert all(e.real < 0 for e in ev), "Am неустойчива!"
    print(f"  Am полюсы: {[f'{e.real:.3f}{e.imag:+.3f}j' for e in ev]}")
    return Am, Bm


def lyapunov_P(Am, Q=None):
    """P: Amᵀ P + P Am = -Q"""
    n = Am.shape[0]
    Q = Q if Q is not None else np.eye(n)*10
    try:
        P = solve_continuous_lyapunov(Am.T, -Q)
        if not np.all(np.linalg.eigvals(P) > 0):
            P = np.eye(n)*5
    except Exception:
        P = np.eye(n)*5
    return P

# =============================================================================
# 2. MIT-ПРАВИЛО
# =============================================================================
def run_MIT(ac, Am, Bm, T, dt, r_func, gam_r=0.8, gam_x=0.8, x0:np.ndarray = None):
    """
    MIT-правило (многомерный вариант).
    Управление:  u = Kr*r + Kx*x
    Адаптация:
      dKr/dt = -gam_r * (BmT P e) ⊗ r
      dKx/dt = -gam_x * (BmT P e) ⊗ x
    """
    n, m = ac.n, ac.m
    P = lyapunov_P(Am)
    
    N = int(T/dt)
    t = np.linspace(0, T, N)

    x   = np.zeros((N, n))
    xm  = np.zeros((N, n))
    e   = np.zeros((N, n))
    u   = np.zeros((N, m))
    # Kr: m x m (усиление по r, r имеет размерность m)
    # Kx: m x n (усиление по x)
    Kr  = np.zeros((N, m, m))
    Kx  = np.zeros((N, m, n))

    #x[0]  = [0.05, 0., 0., 0.]
    #xm[0]  = [0.0, 0., 0., 0.]
    x[0] = x0 if x0 is not None else np.zeros(n)
    xm[0]  = [0.0, 0.]
    Kr[0] = np.eye(m) * 0.05

    for k in range(N-1):
        rk  = r_func(t[k])
        ek  = x[k] - xm[k]
        e[k]= ek

        uk  = Kr[k] @ rk + Kx[k] @ x[k]
        uk  = np.clip(uk, -0.5, 0.5)
        u[k]= uk

        # Чувствительность (MIT-приближение через P)
        v   = Bm.T @ P @ ek          # m-вектор
        dKr = -gam_r * np.outer(v, rk)
        dKx = -gam_x * np.outer(v, x[k])

        Kr[k+1] = np.clip(Kr[k] + dt*dKr, -6., 6.)
        Kx[k+1] = np.clip(Kx[k] + dt*dKx, -6., 6.)

        x[k+1]  = ac.step_rk4(x[k],  uk, dt)
        #x[k+1]  = ac.step_rk1(x[k],  uk, dt)
        xm[k+1] = (xm[k] + dt*(Am@xm[k] + Bm@rk +
                   Am@(xm[k]+dt/2*(Am@xm[k]+Bm@rk))*0 )  # упрощённый Эйлер
                  )
        # Правильный РК4 для модели:
        f = lambda q: Am@q + Bm@rk
        k1=f(xm[k]); k2=f(xm[k]+dt/2*k1)
        k3=f(xm[k]+dt/2*k2); k4=f(xm[k]+dt*k3)
        xm[k+1] = xm[k] + dt/6*(k1+2*k2+2*k3+k4)
        
    e[-1] = x[-1]-xm[-1]; u[-1]=u[-2]
    return dict(t=t, x=x, xm=xm, e=e, u=u, Kr=Kr, Kx=Kx, label="MIT-правило")


# =============================================================================
# 3. MRAC ПО ВЫХОДУ
# =============================================================================
def run_MRAC_output(ac, Am, Bm, T, dt, r_func, gam_y=1.0, gam_r=0.5, x0:np.ndarray = None):
    """
    MRAC по выходу (y=Cx, C=I4).
    u = Ky*y + Kr*r
    dKy/dt = -gam_y * outer(BmT P e, y)
    dKr/dt = -gam_r * outer(BmT P e, r)
    """
    n, m = ac.n, ac.m
    #C = np.eye(n)      # все состояния наблюдаемы
    C = np.diag([0.,1])
    P = lyapunov_P(Am)
    #print(f"  P Ляпунова полюсы: {[f'{p}' for p in P]}")
    N = int(T/dt)
    t = np.linspace(0, T, N)

    x   = np.zeros((N, n))
    xm  = np.zeros((N, n))
    e   = np.zeros((N, n))
    u   = np.zeros((N, m))
    Ky  = np.zeros((N, m, n))   # m x p (p=n=2)
    Kr  = np.zeros((N, m, m))   # m x m

    #x[0]  = [0.05, 0., 0., 0.]
    #xm[0]  = [0.0, 0., 0., 0.]
    x[0] = x0 if x0 is not None else np.zeros(n)
    xm[0]  = [0.0, 0.]
    Kr[0] = np.eye(m)*0.05

    for k in range(N-1):
        rk  = r_func(t[k])
        yk  = C @ x[k]
        ek  = x[k] - xm[k]
        e[k]= ek

        uk  = Ky[k]@yk + Kr[k]@rk
        uk  = np.clip(uk, -0.5, 0.5)
        u[k]= uk
        #v   = Bm.T @ P @ ek
        v   = ek.T @ P @ ac.B
        dKy = -gam_y * np.outer(v, yk)
        dKr = -gam_r * np.outer(v, rk)

        Ky[k+1] = np.clip(Ky[k]+dt*dKy, -8., 8.)
        Kr[k+1] = np.clip(Kr[k]+dt*dKr, -8., 8.)

        x[k+1] = ac.step_rk4(x[k], uk, dt)
        f = lambda q: Am@q+Bm@rk
        k1=f(xm[k]); 
        k2=f(xm[k]+dt/2*k1)
        k3=f(xm[k]+dt/2*k2); 
        k4=f(xm[k]+dt*k3)
        xm[k+1]=xm[k]+dt/6*(k1+2*k2+2*k3+k4)

    e[-1]=x[-1]-xm[-1]; u[-1]=u[-2]
    return dict(t=t,x=x,xm=xm,e=e,u=u,Ky=Ky,Kr=Kr,label="MRAC по выходу")


# =============================================================================
# 4. MRAC ПО Фазовым координатам (STATE FEEDBACK MRAC)
# =============================================================================
def run_MRAC_input(ac, Am, Bm, T, dt, r_func, gam_x=1.50, gam_r=1.50, x0:np.ndarray = None):
    """
    MRAC по состоянию (прямой, ляпуновский).
    u = Kx*x + Kr*r
    Ляпуновский закон (B известна):
      dKx/dt = -gam_x * outer(B^T P e, x)
      dKr/dt = -gam_r * outer(B^T P e, r)
    Условия совпадения: A+B Kx* = Am, B Kr* = Bm
    """
    n, m = ac.n, ac.m
    B = ac.B
    P = lyapunov_P(Am)
    N = int(T/dt)
    t = np.linspace(0, T, N)

    x   = np.zeros((N, n))
    xm  = np.zeros((N, n))
    e   = np.zeros((N, n))
    u   = np.zeros((N, m))
    Kx  = np.zeros((N, m, n))
    Kr  = np.zeros((N, m, m))

    #x[0]  = [0.05, 0., 0., 0.]
    #xm[0]  = [0.0, 0., 0., 0.]
    x[0] = x0 if x0 is not None else np.zeros(n)
    xm[0]  = [0.0, 0.]
    # Начальное Kr из matching: B Kr* = Bm => Kr* = pinv(B)*Bm
    #Bpinv = np.linalg.pinv(B)          # 1x2
    #Kr[0] = Bpinv @ Bm                 # 1x2 @ 2x1 = 1x1  ✓

    for k in range(N-1):
        rk  = r_func(t[k])
        ek  = x[k] - xm[k]
        e[k]= ek

        uk  = Kx[k]@x[k] + Kr[k]@rk
        uk  = np.clip(uk, -0.5, 0.5)
        u[k]= uk

        v   = B.T @ P @ ek             # m-вектор (B.T: 2x4, P e: 4)
        dKx = -gam_x * np.outer(v, x[k])
        dKr = -gam_r * np.outer(v, rk)

        Kx[k+1] = np.clip(Kx[k]+dt*dKx, -10., 10.)
        Kr[k+1] = np.clip(Kr[k]+dt*dKr, -10., 10.)

        x[k+1] = ac.step_rk4(x[k], uk, dt)
        f = lambda q: Am@q+Bm@rk
        k1=f(xm[k]); k2=f(xm[k]+dt/2*k1)
        k3=f(xm[k]+dt/2*k2); k4=f(xm[k]+dt*k3)
        xm[k+1]=xm[k]+dt/6*(k1+2*k2+2*k3+k4)

    e[-1]=x[-1]-xm[-1]; u[-1]=u[-2]
    return dict(t=t,x=x,xm=xm,e=e,u=u,Kx=Kx,Kr=Kr,label="MRAC по фазовым координатам")

# =============================================================================
# 5. БЕЗ УПРАВЛЕНИЯ
# =============================================================================
def run_open(ac, T, dt, r_func, x0:np.ndarray = None):
    n, m = ac.n, ac.m
    N = int(T/dt); 
    t = np.linspace(0,T,N)
    
    x = np.zeros((N,ac.n)); 
    #x[0]  = [0.05, 0., 0., 0.]
    #xm[0]  = [0.0, 0., 0., 0.]
    x[0] = x0 if x0 is not None else np.zeros(n)
    u = np.zeros((N, m));
    
    for k in range(N-1):
        rk = r_func(t[k])
        uk  = np.clip(rk, -0.5, 0.5)
        u[k]= uk
        x[k+1]=ac.step_rk4(x[k], u[k], dt)
    return dict(t=t,x=x,u=u,label="Без управления")

# =============================================================================
# МНК-ИДЕНТИФИКАТОР ПРОСТРАНСТВА СОСТОЯНИЙ
# =============================================================================

class RLSIdentifier:
    """
    Рекурсивный МНК-идентификатор матриц A и B.

    Модель: ẋ ≈ A•x + B•u  →  для каждой строки i:
        dx_i ≈ φᵀ • θ_i,   φ = [x; u] ∈ ℝⁿ⁺ᵐ,   θ_i = [a_i; b_i]

    Обновление (стандартный РМК с забыванием λ):
        K[k]        = P[k-1]•φ / (λ + φᵀ•P[k-1]•φ)
        θ_i[k]     = θ_i[k-1] + K[k]•ε_i[k]
        P[k]        = (λ•I - K[k]•φᵀ)•P[k-1]  
        ε_i[k]     = dx_i[k] - φᵀ•θ_i[k-1]   ← ошибка предсказания
    """

    def __init__(self, n: int, m: int,
                 lam: float = 0.98,
                 P0_scale: float = 1e4):
        """
        n       — размерность состояния
        m       — число входов
        lam     — коэффициент забывания (0 < λ ≤ 1)
        P0_scale — начальная неопределённость
        """
        self.n   = n
        self.m   = m
        self.lam = lam
        self.p   = n + m      # размерность регрессора φ

        # Θ: (p × n) — каждый столбец θ_i = [a_i; b_i]
        self.Theta = np.zeros((self.p, n))
        # P — общая для всех строк (одинаковый регрессор)
        self.P = P0_scale * np.eye(self.p)
        self.k     = 0         # счётчик измерений
        self.eps   = None      # последняя ошибка предсказания

    @property
    def A_hat(self) -> np.ndarray:
        """Оценка A: (n × n) — транспонируем Theta[:n, :]."""
        return self.Theta[:self.n, :].T

    @property
    def B_hat(self) -> np.ndarray:
        """Оценка B: (n × m)."""
        return self.Theta[self.n:, :].T

    def update(self, x: np.ndarray, u: np.ndarray,
               dx: np.ndarray) -> None:
        """
        Один рекурсивный шаг МНК.

        x   — текущее состояние (n,)
        u   — текущее управление (m,)
        dx  — оценка производной ẋ (n,)
        """
        self.k += 1
        phi  = np.concatenate([x, u])          # регрессор (p,)
        # Скалярное произведение в знаменателе
        denom = self.lam + phi @ self.P @ phi   # скаляр
        # Матрица усиления Калмана-РМК
        K_rls = self.P @ phi / denom            # (p,)
        
        # Ошибка предсказания: ε = dx - Θᵀ φ  (n,)
        eps   = dx - self.Theta.T @ phi      #(n,)
        self.eps = eps
        # Обновление параметров: каждый столбец Theta
        self.Theta += np.outer(K_rls, eps)     # (p × n) += outer((p,),(n,))

        # Обновление P (формула Йозефа для численной устойчивости)
        I_Kphi = self.lam*np.eye(self.p) - np.outer(K_rls, phi)
        self.P  = (I_Kphi @ self.P) 

        # Симметризация (защита от ошибок округления)
        self.P  = (self.P + self.P.T) / 2
        #if (self.k < 305)and(self.k > 105):
        #    print(self.Theta)
        
    def is_ready(self, min_samples: int = None) -> bool:
        """Проверка готовности: достаточно данных для надёжной оценки."""
        if min_samples is None:
            min_samples = 3 * self.p   # эмпирическое правило
        return self.k >= min_samples

    def condition_number(self) -> float:
        """Число обусловленности P (чем меньше, тем лучше идентификация)."""
        sv = np.linalg.svd(self.P, compute_uv=False)
        return sv[0] / (sv[-1] + 1e-12)



# =============================================================================
# СИНТЕЗ ПО МЕТОДУ АККЕРМАНА
# =============================================================================

def controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Матрица управляемости: C = [B | AB | A²B | ... | Aⁿ⁻¹B]
    Для m=1 (SISO): квадратная n×n.
    """
    n = A.shape[0]
    C = B.copy()
    Ak = np.eye(n)
    for _ in range(1, n):
        Ak = Ak @ A
        C  = np.hstack([C, Ak @ B])
    return C


def char_poly_matrix(A: np.ndarray, poles: np.ndarray) -> np.ndarray:
    """
    Вычисляет желаемый характеристический полином φ(A).
    Если желаемые полюса: {p₁, p₂, ..., pₙ}, то
        φ(s) = (s-p₁)(s-p₂)•••(s-pₙ) = sⁿ + a₁sⁿ⁻¹ + ... + aₙ
    Подставляем матрицу: φ(A) = Aⁿ + a₁Aⁿ⁻¹ + ... + aₙI
    """
    n = A.shape[0]
    # Коэффициенты характеристического полинома по корням
    coeffs = np.poly(poles)           # [1, a₁, a₂, ..., aₙ] (убыв. степень)

    # φ(A) = Aⁿ + a₁Aⁿ⁻¹ + ... + aₙI
    phi_A = np.zeros_like(A, dtype=complex)
    A_pow = np.eye(n, dtype=complex)
    for c in reversed(coeffs):
        phi_A += c * A_pow
        A_pow  = A_pow @ A
    return phi_A.real



def ackermann(A: np.ndarray, B: np.ndarray,
              poles: np.ndarray,
              rcond_thresh: float = 1e-8):
    """
    Формула Аккермана (SISO, m=1):
        K = eₙᵀ • C⁻¹ • φ(A)

    где:
        eₙ = [0, 0, ..., 0, 1]    — последний базисный вектор
        C   = [B|AB|...|Aⁿ⁻¹B]   — матрица управляемости
        φ(A) — желаемый характеристический полином, вычисленный в A

    Возвращает:
        K       — матрица обратной связи (1 × n)
        success — успешен ли расчёт (C невырождена)
    """
    n = A.shape[0]
    C_mat = controllability_matrix(A, B)     # n × n (для SISO)

    # Проверка управляемости
    rank = matrix_rank(C_mat)
    if rank < n:
        return np.zeros((1, n)), False

    # Проверка числа обусловленности
    cond = np.linalg.cond(C_mat)
    if cond > 1.0 / rcond_thresh:
        return np.zeros((1, n)), False

    en = np.zeros((1, n))
    en[0, -1] = 1.0              # eₙᵀ = [0,...,0,1]

    phi_A = char_poly_matrix(A, poles)

    try:
        # K = eₙᵀ • C⁻¹ • φ(A)
        K = en @ np.linalg.solve(C_mat, phi_A)
        return K, True
    except np.linalg.LinAlgError:
        return np.zeros((1, n)), False

def compute_Kr(A_cl: np.ndarray, B: np.ndarray, C_out: np.ndarray) -> float:
    """
    Предварительный усилитель для нулевой статической ошибки:
        Kr = -1 / (C•(A_cl)⁻¹•B)
    При C = eᵢᵀ (выход = i-я переменная состояния).
    """
    try:
        val = C_out @ np.linalg.solve(A_cl, B)
        if abs(val[0, 0]) < 1e-10:
            return 1.0
        return float(-1.0 / val[0, 0])
    except Exception:
        return 1.0
    
class AdaptivePolePlacementController:
    """
    Косвенный адаптивный регулятор:
      1. МНК-идентификатор → Â(t), B̂(t)
      2. Аккерман(Â, B̂, poles_desired) → K(t)
      3. u = -K(t)•x + Kr•r
    """

    def __init__(self, n: int, m: int,
                 poles_desired: np.ndarray,
                 lam: float = 0.97,
                 update_period: int = 10,
                 min_samples: int = None):
        """
        poles_desired  — желаемые полюсы замкнутой системы
        lam            — коэффициент забывания РМК
        update_period  — пересчёт K каждые update_period шагов
        """
        self.n = n; self.m = m
        self.poles = poles_desired
        self.update_period = update_period

        self.rls = RLSIdentifier(n, m, lam=lam)
        self.K   = np.zeros((m, n))      # текущая матрица регулятора
        self.Kr  = 1.0                   # предварительный усилитель
        self.K_history = []              # история K для анализа
        self.success_history = []        # флаг успеха Аккермана
        self.ready = False
        self.min_samples = min_samples or 3*(n+m)
        self._step_counter = 0
        
    def compute_dx(self, x_prev: np.ndarray, x_curr: np.ndarray,
                   dt: float) -> np.ndarray:
        """Конечно-разностная оценка производной."""
        return (x_curr - x_prev) / dt

    def update(self, x_prev: np.ndarray, x_curr: np.ndarray,
               u_prev: np.ndarray, dt: float) -> None:
        """Шаг идентификатора и (опционально) пересчёт K."""
        dx = self.compute_dx(x_prev, x_curr, dt)
        self.rls.update(x_prev, u_prev, dx)
        self._step_counter += 1
        #if (self._step_counter < 50):
        #    print(self.rls.P)
        #    print(self.rls.Theta)
        # Пересчёт K с заданной периодичностью
        if (self._step_counter % self.update_period == 0 and
                self.rls.is_ready(self.min_samples)):
            self._recompute_K()

    def _recompute_K(self) -> None:
        """Применяет формулу Аккермана к текущим оценкам Â, B̂."""
        Ah = self.rls.A_hat
        Bh = self.rls.B_hat
        K_new, success = ackermann(Ah, Bh, self.poles)
        self.success_history.append(success)
        
        if success:
            self.K  = K_new
            A_cl    = Ah - Bh @ K_new
            C_out   = np.zeros((1, self.n)); 
            C_out[0, 0] = 1.0
            self.Kr = compute_Kr(A_cl, Bh, C_out)
            self.ready = True
        
        
        self.K_history.append(self.K.copy())

    def control(self, x: np.ndarray, r: float = 0.0) -> np.ndarray:
        """Вычисляет управляющий сигнал u = -K•x + Kr•r."""
        u = -self.K @ x + self.Kr * r
        return np.clip(u, -.5, .5)     # ограничение привода

def run_MNK(ac,
            controller: AdaptivePolePlacementController,
            T,
            dt,
            r_func,
            x0:np.ndarray = None,
            noise_id: float = 0.0):
    """
    Полная симуляция адаптивного регулятора c МНК - идентификатором.
    noise_id — шум измерений (для испытания робастности идентификации).
        u = -Kx*x + Kr*r
        
    Условия совпадения: A+B Kx* = Am, B Kr* = Bm
    """
    
    n, m = ac.n, ac.m
    N = int(T/dt)
    t = np.linspace(0, T, N)

    x   = np.zeros((N, n))
    u   = np.zeros((N, m))
    r_v = np.zeros(N)
    Kt  = np.zeros((N, m, n))
    Ahat= np.zeros((N, n, n))
    Bhat= np.zeros((N, m, n))
    Kr  = np.zeros((N, m))
    eps_t = np.zeros((N, n))
    ready = np.zeros(N,dtype=bool)
    
    #P   = np.zeros((N, n+1, n+1))
    
    x[0] = x0 if x0 is not None else np.zeros(n)
    
    
    
    for k in range(N-1):
        rk  = r_func(t[k])
        r_v[k] = rk
        
        # Управление
        uk   = controller.control(x[k], rk)
        Atmp = controller.rls.A_hat
        Btmp = controller.rls.B_hat
        a11k, a12k, a21k, a22k = Atmp[0,0],Atmp[0,1],Atmp[1,0],Atmp[1,1]
        b1k, b2k = Btmp[0], Btmp[1]
        u[k] = uk
        Ahat[k,0,0],Ahat[k,0,1],Ahat[k,1,0],Ahat[k,1,1] = a11k,a12k,a21k,a22k
        Bhat[k,0,0],Bhat[k,0,1] = b1k,b2k
        
        # Следующее состояние объекта
        x[k+1] = ac.step_rk4(x[k], uk, dt)
        # Измерение (с возможным шумом)
        x_meas = x[k] + noise_id * np.random.randn(n)
        
        # Обновление идентификатора
        if k > 0:
            controller.update(x_meas, x[k+1], uk, dt)
            if controller.rls.eps is not None:
                eps_t[k] = controller.rls.eps

        Kt[k]   = controller.K
        Kr[k]   = controller.Kr
        ready[k]  = controller.ready
        
        r_v[-1]  = r_func(t[-1])
        u[-1]    = u[-2]
        Kt[-1]  = Kt[-2]
        ready[-1] = ready[-2]
        Ahat[-1,:,:]=Ahat[-2,:,:]
        Bhat[-1,:,:]=Bhat[-2,:,:]
        
    return dict(t      = t,
                x      = x,
                e      = eps_t,
                u      = u,
                Kx     = Kt,
                Kr     = Kr,
                r      = r_v,
                ready  = ready,
                Ahat   = Ahat,
                Bhat   = Bhat,
                A_hat_f= controller.rls.A_hat.copy(),
                B_hat_f= controller.rls.B_hat.copy(),
                K_f    = controller.K.copy(),
                label  = "Адаптивный МНК + Аккерман")
    


# =============================================================================
# 6. ГРАФИКИ
# =============================================================================
#SLBLS = [r"$\beta$ [рад]", r"$\omega_x$ [рад/с]", r"$\omega_y$ [рад/с]", r"$\varphi$ [рад]"]
#SSHRT = ["β","wx","wy","φ"]

SLBLS = [r"$\beta$ [рад]", r"$\omega_y$ [рад/с]"]
SSHRT = ["β","wy"]


def plot_main(ol, mit, my, mu, islAk):
    fig = plt.figure(figsize=(28,14))
    fig.suptitle("Адаптивное управление боковым движением ЛА\n"
                 "MIT-правило  ·  MRAC по выходу  ·  MRAC по фазовым координатам",
                 fontsize=14, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2,3,fig,hspace=0.52,wspace=0.38,top=0.93,bottom=0.06)

    ds = [
        (ol,    C_['none'], "Исходная динамика",    ":",3.0),
        (mit,   C_['mit'],  "MIT",                  "-", 2.0),
        (my,    C_['mracy'],"MRAC-выход",           "-.",2.0),
        (mu,    C_['mracx'],"MRAC-фазовые коорд.",  "-", 1.5),
        (islAk, C_['mracu'],"МНК + Аккерман",       ":", 2.2),
    ]

    # Колонка 1 — состояния
    for i in range(2):
        ax=fig.add_subplot(gs[i,0])
        for res,col,lbl,ls,lw in ds:
            ax.plot(res['t'],res['x'][:,i],color=col,label=lbl,ls=ls,lw=lw)
        if 'xm' in mit:
            ax.plot(mit['t'],mit['xm'][:,i],color=C_['ref'],lw=4,
                    ls=':',alpha=0.7,label="Эталон")
        ax.set_ylabel(SLBLS[i],fontsize=9)
        if i==0: ax.set_title("Состояния",fontweight='bold'); ax.legend(fontsize=9)
        if i==1: ax.set_xlabel("t [с]")

    # Колонка 2 — ошибки
    for i in range(2):
        ax=fig.add_subplot(gs[i,1])
        for res,col,lbl,_,lw in ds[1:]:
            ax.plot(res['t'],res['e'][:,i],color=col,label=lbl,lw=lw)
        ax.axhline(0,color='k',lw=0.7,ls='--')
        ax.set_ylabel(f"e_{SSHRT[i]}",fontsize=9)
        if i==0: ax.set_title("Ошибки слежения e=x-xm",fontweight='bold'); ax.legend(fontsize=9)
        if i==1: ax.set_xlabel("t [с]")

    # Колонка 3 — управление и нормы
    for i in range(1):
        ax=fig.add_subplot(gs[i,2])
        #lbl_u=["δa (элерон) [рад]","δr (руль напр.) [рад]"][i]
        lbl_u=["δr (руль напр.) [рад]"][i]
        for res,col,lbl,_,lw in ds:
            ax.plot(res['t'],res['u'][:,i],color=col,label=lbl,lw=lw)
        #ax.axhline(0,color='k',lw=0.7,ls='--')
        ax.set_ylabel(lbl_u,fontsize=9)
        if i==0: ax.set_title("Управляющие сигналы",fontweight='bold'); ax.legend(fontsize=9)
        if i==0: ax.set_xlabel("t [с]")

    ax=fig.add_subplot(gs[1,2])
    for res,col,lbl,_,lw in ds[1:]:
        ax.semilogy(res['t'],np.maximum(np.linalg.norm(res['e'],axis=1),1e-9),
                    color=col,label=lbl,lw=lw)
    ax.set_title("Норма ошибки (лог.)",fontweight='bold')
    ax.set_ylabel(r"$\|e\|_2$"); ax.set_xlabel("t [с]"); ax.legend(fontsize=8)

    #ax=fig.add_subplot(gs[3,2])
    #dt_loc=mit['t'][1]-mit['t'][0]
    #for res,col,lbl,_,lw in ds[1:]:
    #    ise=np.cumsum(np.sum(res['e']**2,axis=1))*dt_loc
    #    ax.plot(res['t'],ise,color=col,label=lbl,lw=lw)
    #ax.set_title("Инт. квадр. ошибка (ISE)",fontweight='bold')
    #ax.set_ylabel(r"$\int\|e\|^2 dt$"); ax.set_xlabel("t [с]"); ax.legend(fontsize=8)
    path = os.getcwd();
    plt.savefig(path+"/fig1_comparison.png",dpi=130,bbox_inches='tight')
    print("  Сохранён: fig1_comparison.png")


def plot_params(mit, my, mu, islAk):
    fig,axes=plt.subplots(2,4,figsize=(28,14))
    fig.suptitle("Эволюция адаптивных параметров",fontsize=14,fontweight='bold')
    t=mit['t']
    m,n=1,2
    cols4=["#1565C0","#00695C","#E65100","#4A148C"]

    # MIT Kr
    ax=axes[0,0]
    for i in range(m):
        for j in range(m):
            ax.plot(t,mit['Kr'][:,i,j],label=f"Kr[{i},{j}]",lw=1.5)
    ax.set_title("MIT: Kr (по заданию)"); ax.legend(fontsize=8); ax.set_xlabel("t [с]")

    # MIT Kx
    ax=axes[1,0]
    for i in range(m):
        for j in range(n):
            ax.plot(t,mit['Kx'][:,i,j],color=cols4[j],ls=['-','--'][i],
                    label=f"Kx[{i},{j}]",lw=1.2,alpha=0.8)
    ax.set_title("MIT: Kx (по состоянию)"); ax.legend(fontsize=7,ncol=2); ax.set_xlabel("t [с]")

    # MRAC-выход Ky
    ax=axes[1,1]
    for i in range(m):
        for j in range(n):
            ax.plot(t,my['Ky'][:,i,j],color=cols4[j],ls=['-','--'][i],
                    label=f"Ky[{i},{j}]",lw=1.2,alpha=0.8)
    ax.set_title("MRAC-выход: Ky"); ax.legend(fontsize=7,ncol=2); ax.set_xlabel("t [с]")

    # MRAC-выход Kr
    ax=axes[0,1]
    for i in range(m):
        for j in range(m):
            ax.plot(t,my['Kr'][:,i,j],label=f"Kr[{i},{j}]",lw=1.5)
    ax.set_title("MRAC-выход: Kr"); ax.legend(fontsize=8); ax.set_xlabel("t [с]")

    # MRAC-вход Kx
    ax=axes[1,2]
    for i in range(m):
        for j in range(n):
            ax.plot(t,mu['Kx'][:,i,j],color=cols4[j],ls=['-','--'][i],
                    label=f"Kx[{i},{j}]",lw=1.2,alpha=0.8)
    ax.set_title("MRAC-фаз.пер.: Kx"); ax.legend(fontsize=7,ncol=2); ax.set_xlabel("t [с]")

    # MRAC-вход Kr
    ax=axes[0,2]
    for i in range(m):
        for j in range(m):
            ax.plot(t,mu['Kr'][:,i,j],label=f"Kr[{i},{j}]",lw=1.5)
    ax.set_title("MRAC-фаз.пер.: Kr"); ax.legend(fontsize=8); ax.set_xlabel("t [с]")
    
    # MНК -
    ax=axes[0,3]
    for i in range(m):
        ax.plot(t,islAk['Ahat'][:,0,0],color=cols4[0],ls='-',
                label=f"Ahat[{1,1}]",lw=1.5,alpha=0.8)
        ax.plot(t,islAk['Ahat'][:,0,1],color=cols4[1],ls='-',
                label=f"Ahat[{1,2}]",lw=1.5,alpha=0.8)
        ax.plot(t,islAk['Ahat'][:,1,0],color=cols4[2],ls='-',
                label=f"Ahat[{2,1}]",lw=1.5,alpha=0.8)
        ax.plot(t,islAk['Ahat'][:,1,1],color=cols4[3],ls='-',
                label=f"Ahat[{2,2}]",lw=1.5,alpha=0.8)
        ax.axhline(-0.17,color=cols4[0],lw=0.7,ls='--')
        ax.axhline(-1.0,color=cols4[1],lw=0.7,ls='--')
        ax.axhline(+0.43,color=cols4[2],lw=0.7,ls='--')
        ax.axhline(-0.52,color=cols4[3],lw=0.7,ls='--')
    ax.set_title("МНК: Ahat"); ax.legend(fontsize=7,ncol=2); ax.set_xlabel("t [с]")
    # MНК -
    ax=axes[1,3]
    for i in range(m):
        ax.plot(t,islAk['Bhat'][:,0,0],color=cols4[0],ls=['-','--'][i],
                label=f"Bhat[{1,1}]",lw=1.2,alpha=0.8)
        ax.plot(t,islAk['Bhat'][:,0,1],color=cols4[1],ls=['-','--'][i],
                label=f"Bhat[{1,2}]",lw=1.2,alpha=0.8)
        ax.axhline(+0.0,color=cols4[0],lw=0.7,ls='--')
        ax.axhline(-.31,color=cols4[1],lw=0.7,ls='--')
    ax.set_title("МНК: Kteta"); ax.legend(fontsize=7,ncol=2); ax.set_xlabel("t [с]")
    
    path = os.getcwd();
    plt.tight_layout()
    plt.savefig(path+"/fig2_params.png",dpi=130,bbox_inches='tight')
    print("  Сохранён: fig2_params.png")

    
    
def plot_phase(ol, mit, my, mu):
    fig=plt.figure(figsize=(28,14))
    fig.suptitle("Фазовые портреты и анализ сходимости",fontsize=14,fontweight='bold')
    gs=gridspec.GridSpec(2,3,fig,hspace=0.42,wspace=0.35)

    ds=[
        (ol,  C_['none'], "Без упр.",   "--",1.5),
        (mit, C_['mit'],  "MIT",        "-", 1.8),
        (my,  C_['mracy'],"MRAC-выход","-.",1.8),
        (mu,  C_['mracx'],"MRAC-фазовые перем.", "-", 1.5),
    ]

    pairs=[(0,1,"β","p"),(0,2,"β","r"),(1,3,"p","φ")]
    for idx,(i,j,xi,xj) in enumerate(pairs):
        ax=fig.add_subplot(gs[0,idx])
        for res,col,lbl,ls,lw in ds:
            ax.plot(res['x'][:,i],res['x'][:,j],color=col,label=lbl,ls=ls,lw=float(lw))
        ax.set_xlabel(f"{xi} [рад или рад/с]"); ax.set_ylabel(f"{xj}")
        ax.set_title(f"ФП: {xi}–{xj}",fontweight='bold')
        if idx==0: ax.legend(fontsize=8)

    # 3D-траектория
    ax3=fig.add_subplot(gs[1,0],projection='3d')
    for res,col,lbl,ls,lw in ds:
        ax3.plot(res['x'][:,0],res['x'][:,1],res['x'][:,2],
                 color=col,label=lbl,lw=float(lw))
    ax3.set_xlabel("β"); ax3.set_ylabel("p"); ax3.set_zlabel("r")
    ax3.set_title("3D: β–p–r",fontweight='bold')
    ax3.legend(fontsize=7)

    # Энергия ошибки по каналам
    ax=fig.add_subplot(gs[1,1])
    dt_loc=mit['t'][1]-mit['t'][0]
    for res,col,lbl,_,lw in ds[1:]:
        for ch,ls2 in zip(range(4),['-','--','-.',':']):
            ax.semilogy(res['t'],np.maximum(np.abs(res['e'][:,ch]),1e-9),
                        color=col,ls=ls2,lw=1.2,alpha=0.75,
                        label=f"{lbl}:{SSHRT[ch]}" if lbl=="MIT" else "_")
    ax.set_title("Ошибки по каналам (лог.)",fontweight='bold')
    ax.set_xlabel("t [с]"); ax.set_ylabel("|e_i|")

    # ISE накопленный
    ax=fig.add_subplot(gs[1,2])
    for res,col,lbl,_,lw in ds[1:]:
        ise=np.cumsum(np.sum(res['e']**2,axis=1))*dt_loc
        ax.plot(res['t'],ise,color=col,label=lbl,lw=float(lw))
    ax.set_title("ISE накопленный",fontweight='bold')
    ax.set_xlabel("t [с]"); ax.set_ylabel(r"$\int \|e\|^2 dt$"); ax.legend(fontsize=9)

    plt.savefig("/fig3_phase.png",dpi=130,bbox_inches='tight')
    print("  Сохранён: fig3_phase.png")

# =============================================================================
# 7. МЕТРИКИ
# =============================================================================
def metrics(results):
    print("\n"+"-"*74)
    print(f"{'Алгоритм':<22}{'ISE':>10}{'IAE':>10}{'e_rms':>10}"
          f"{'u_rms δa':>12}{'u_rms δr':>12}")
    print("-"*74)
    for r in results:
        dt=r['t'][1]-r['t'][0]
        if 'e' in r:
            e2=np.sum(r['e']**2,axis=1)
            ise=np.sum(e2)*dt; iae=np.sum(np.sqrt(e2))*dt
            erms=np.sqrt(np.mean(e2))
        else: ise=iae=erms=float('nan')
        if 'u' in r:
            ua=np.sqrt(np.mean(r['u'][:,0]**2))
            #ur=np.sqrt(np.mean(r['u'][:,1]**2))
        #else: ua=ur=float('nan')
        #print(f"  {r['label']:<20}{ise:>10.4f}{iae:>10.4f}{erms:>10.4f}"
        #      f"{ua:>12.4f}{ur:>12.4f}")
    print("-"*74)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n"+"═"*60)
    print("  ЛАБОРАТОРНАЯ РАБОТА")
    print("  Адаптивное управление боковым движением ЛА")
    print("═"*60)

    T=20.; dt=0.01
    x0  = [0., 0.]
    # Объект (параметры на 20% отличаются от номинала)
    ac = Aircraft(scale=1.2)
    #ac.info()

    print("\n  Построение эталонной модели...")
    Am, Bm = make_reference_model(Aircraft(scale=1.0))  # номинал
    ac.Am, ac.Bm = Am, Bm
    ac.info()
    # Задание: ступенька по рулю + синус по элерону
    def r_func(t):
        # da = 0.05*np.sin(0.3*t)
        da = 0.05*np.sign(np.sin(0.2*t*(2*np.pi)-0.2*(2*np.pi)) if t>1. else 0.)
        #dr = 0.03*(1. if t>5. else 0.)
        #base = 0.5 * (1.0 if 10 < t < 25 else -0.3 if t > 30 else 0.0)
        #return np.array([base + 0.1 * np.sin(0.5*t*(2*np.pi))])
        return np.array([da])
    
    # ── Адаптивный регулятор ──────────────────────────────────────────────────
    ctrl = AdaptivePolePlacementController(
        n              = ac.n,
        m              = ac.m,
        poles_desired  = ac.DESIRED_POLES,
        lam            = 0.99,           # коэффициент забывания
        update_period  = 20,             # пересчёт K каждые 20 шагов
        min_samples    = 30,             # минимум измерений до первого K
    )

    print("\n  [1/5] Без управления...")
    ol = run_open(ac, T, dt, r_func)

    print("  [2/5] MIT-правило (γr=1000, γx=1000)...")
    mit = run_MIT(ac, Am, Bm, T, dt, r_func, x0=x0, gam_r=1000, gam_x=1000)

    print("  [3/5] MRAC по выходу (γy=50, γr=300)...")
    my = run_MRAC_output(ac, Am, Bm, T, dt, r_func, x0=x0, gam_y=50, gam_r=300)

    print("  [4/5] MRAC по фазовым (γx=1500, γr=1500)...")
    mx = run_MRAC_input(ac, Am, Bm, T, dt, r_func, x0=x0, gam_x=1500, gam_r=1500)
    
    print("  [5/5] Адаптивный регулятор (МНК + Аккерман)...")
    islAk = run_MNK(ac, ctrl, T, dt, r_func, x0=x0)
    
    #metrics([ol, mit, my, mx])

    print("\n  Построение графиков...")
    
    #plot_main0(ol, mit)
    #plot_main1(ol, mit, my)
    #plot_main2(ol, mit, my, mx)
    plot_main(ol, mit, my, mx, islAk)
    
    plot_params(mit, my, mx, islAk)
    # plot_phase(ol, mit, my, mu)
    '''
    print("\n"+"═"*60)
    print("  ВОПРОСЫ ДЛЯ АНАЛИЗА")
    print("─"*60)
    print("  1. MIT: увеличьте gam_r до 3.0 — что происходит?")
    print("  2. Сравните ISE трёх алгоритмов. Какой лучше?")
    print("  3. MRAC-вход требует знания B. Что если B×0.5?")
    print("  4. Добавьте шум σ=0.005 к x[k] — влияние на сходимость?")
    print("  5. Попробуйте scale=2.0 (большая неопределённость).")
    print("═"*60)
    '''
if __name__=="__main__":
    main()
