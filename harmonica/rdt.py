"""
Leading-order RDTs

Details
-------

h_x = x_hat - i*p_x_hat = A_x*exp(i*theta_x) + ...
theta_x = 2*pi*Q_x*n + phi_x
A_x = sqrt(2*I_x)

The normal-form generating-function indices are (j,k,l,m) with N = j+k+l+m, at first order in that generating function:

H(1-j+k, m-l) = -2*i*j*f_jklm*A_x**(j+k-1)*A_y**(l+m)*exp(i*((1-j+k)*phi_x + (m-l)*phi_y))
V(k-j, 1-l+m) = -2*i*l*f_jklm*A_x**(j+k)*A_y**(l+m-1)*exp(i*((k-j)*phi_x + (1-l+m)*phi_y))

H and V are complex Fourier coefficients with a negative sign in the Fourier transform
Physical coordinates must be Floquet-normalized before spectral analysis

References
----------
Bartolini & Schmidt, Part. Accel. 59 (1998) 93
Franchi et al., Phys. Rev. ST Accel. Beams 17 (2014) 074001

"""
from __future__ import annotations

from numbers import Integral

import torch

from .data import Data
from .decomposition import Decomposition
from .frequency import Frequency
from .parameterization import cs_normal
from .window import Window

class RDT():
    """
    Analyze normalized signals

    Parameters
    ----------
    x, y: torch.Tensor
        real normalized positions or complex h = q_hat - i*p_hat
        Use from_position/from_coordinates for physical input
        Subtract the closed orbit beforehand
        Samples must be synchronized, equally spaced by one turn and in the same units at all BPMs
    tunes: tuple or torch.Tensor
        Optional (Qx, Qy) in (0,1)
        Otherwise estimate with Frequency and take the median across BPMs
        Real data alone resolve only the (0, 0.5)
    window: Window
        Optional matching real Window
        Default is cosine window of order 1
    method: str
        Existing Frequency method used when tunes are not supplied
    f_range: tuple
        Optional pair of frequency search intervals
    separation: float
        Minimum separation of distinct predicted lines in Fourier bins

    """
    def __init__(self,
                 x:torch.Tensor,
                 y:torch.Tensor,
                 *,
                 tunes:torch.Tensor=None,
                 window:Window=None,
                 method:str='parabola',
                 f_range:tuple=None,
                 separation:float=2.0) -> None:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if y.ndim == 1:
            y = y.unsqueeze(0)
        self.x, self.y = x.clone(), y.clone()
        self.size, self.length = x.shape
        self.position = not x.is_complex()
        self.dtype, self.device = x.real.dtype, x.device
        self.separation = separation
        self.window = window if window is not None else Window(self.length, 'cosine_window', 1.0, dtype=self.dtype, device=self.device)
        if tunes is None:
            bounds = (0.0, 0.5 if self.position else 1.0)
            ranges = (bounds, bounds) if f_range is None else f_range
            estimates = []
            for signal, bounds in zip((self.x, self.y), ranges):
                data = Data.from_data(self.window, signal)
                data.window_remove_mean()
                data.window_apply()
                frequency = Frequency(data, f_range=bounds)
                frequency(method)
                estimates.append(frequency.frequency.median())
            tunes = torch.stack(estimates)
        self.tunes = torch.as_tensor(tunes, dtype=self.dtype, device=self.device).clone()
        self._coefficient = {}
        fundamental = torch.stack([self.coefficient('x', (1, 0)), self.coefficient('y', (0, 1))], dim=-1)
        self.amplitude = fundamental.abs()*(2.0 if self.position else 1.0)
        self.phase = fundamental.angle()


    @classmethod
    def from_position(cls,
                      x:torch.Tensor,
                      y:torch.Tensor,
                      *,
                      beta:torch.Tensor,
                      **kwargs) -> RDT:
        """
        Normalize physical positions by sqrt(beta)
        
        """
        beta = torch.as_tensor(beta, dtype=x.dtype, device=x.device)
        size = 1 if x.ndim == 1 else x.shape[0]
        if beta.shape == (2, ):
            beta = beta.expand(size, 2)
        return cls(x/beta[:, 0, None].sqrt(), y/beta[:, 1, None].sqrt(), **kwargs)


    @classmethod
    def from_coordinates(cls,
                         coordinates:torch.Tensor,
                         *,
                         normalized:bool=False,
                         normal:torch.Tensor=None,
                         alpha:torch.Tensor=None,
                         beta:torch.Tensor=None,
                         **kwargs) -> RDT:
        """
        Construct h = q_hat-i*p_hat from (BPM, 4, turn) or (4, turn) real data

        Coordinates are ordered (x, px, y, py)
        Supply normalized=True, a normal matrix mapping normalized to physical coordinates, or uncoupled alpha and beta (BPM,2)
        Normal matrices may have shape (4,4) or (BPM,4,4)
        Use Twiss.get_momenta_lstsq for reconstruction/denoising beforehand
        
        """
        if coordinates.ndim == 2:
            coordinates = coordinates.unsqueeze(0)
        size, _, _ = coordinates.shape
        dtype, device = coordinates.dtype, coordinates.device
        if not normalized:
            if normal is None:
                alpha = torch.as_tensor(alpha, dtype=dtype, device=device)
                beta = torch.as_tensor(beta, dtype=dtype, device=device)
                if alpha.shape == (2,):
                    alpha = alpha.expand(size, 2)
                if beta.shape == (2,):
                    beta = beta.expand(size, 2)
                normal = torch.stack([cs_normal(ax, bx, ay, by, dtype=dtype, device=device) for (ax, ay), (bx, by) in zip(alpha, beta)])
            normal = torch.as_tensor(normal, dtype=dtype, device=device)
            coordinates = torch.linalg.solve(normal, coordinates)
        x, px, y, py = coordinates.unbind(dim=1)
        return cls(torch.complex(x, -px), torch.complex(y, -py), **kwargs)


    @staticmethod
    def indices(order:int,
                *,
                independent:bool=False) -> list:
        """
        Enumerate nonnegative (j,k,l,m) with total degree equal to order.

        With independent=True retain the lexicographically larger member of each conjugate pair
        Detuning indices are included but cannot be estimated

        """
        result = []
        for j in range(order + 1):
            for k in range(order - j + 1):
                for l in range(order - j - k + 1):
                    m = order - j - k - l
                    index = (j, k, l, m)
                    if not independent or index >= (k, j, m, l):
                        result.append(index)
        return result


    @staticmethod
    def conjugate(index:tuple) -> tuple:
        """
        Index of the complex conjugate RDT for a real generating function
        
        """
        j, k, l, m = index
        return (k, j, m, l)


    @staticmethod
    def line(index:tuple,
             plane:str) -> tuple:
        """
        Signed harmonic labels
        
        The coefficient vanishes when j=0 (x) or l=0 (y)
        
        """
        RDT.conjugate(index)
        j, k, l, m = index
        if plane == 'x':
            return (1-j+k, m-l)
        if plane == 'y':
            return (k-j, 1-l+m)


    def harmonics(self,
                  order:int) -> dict:
        """
        Signed harmonic labels through degree order-1 and frequencies in [0,1)
        
        """
        self.indices(order)
        return Frequency.harmonics(order-1, self.tunes.tolist(), offset=0.0, signed=True)


    def coefficient(self,
                    plane:str,
                    line:tuple) -> torch.Tensor:
        """
        Windowed two-sided Fourier coefficient at line dot tunes one per BPM

        Reuses harmonic_sum on real/imaginary parts
        No extra windowing, mean subtraction or one-sided amplitude conversion is applied to the data
        This low-level method does not check spectral isolation

        """
        key = (plane, tuple(line))
        if key not in self._coefficient:
            signal = self.x if plane == 'x' else self.y
            frequency = (self.tunes*torch.tensor(line, dtype=self.dtype, device=self.device)).sum().remainder(1.0)
            param, _ = Decomposition.harmonic_sum(frequency, self.window.window, signal.real)
            value = torch.complex(param[:, 0], -param[:, 1])/2.0
            if signal.is_complex():
                param, _ = Decomposition.harmonic_sum(frequency, self.window.window, signal.imag)
                value = value + 0.5j*torch.complex(param[:, 0], -param[:, 1])
            self._coefficient[key] = value
        return self._coefficient[key]


    @staticmethod
    def contributors(order:int,
                     plane:str,
                     line:tuple,
                     *,
                     position:bool=False) -> list:
        """
        Symbolic contributors to i*C*exp(-i*line.phi), before action division

        For complex data the coefficient is additionally divided by 2
        Each record gives index, conjugated, multiplier and amplitude powers
        Position data include the negative conjugate contribution at -line
        """
        result = []
        for index in RDT.indices(order):
            j, k, l, m = index
            harmonic = RDT.line(index, plane)
            factor = j if plane == 'x' else l
            if factor == 0:
                continue
            powers = (j+k-1, l+m) if plane == 'x' else (j+k, l+m-1)
            if harmonic == tuple(line):
                result.append(dict(index=index, conjugated=False, multiplier=factor, powers=powers))
            if position and harmonic == tuple(-i for i in line):
                result.append(dict(index=index, conjugated=True, multiplier=-factor, powers=powers))
        return result


    def _check_line(self,
                    order:int,
                    plane:str,
                    line:tuple,
                    *,
                    carrier:bool=False) -> None:
        """
        
        Reject DC, carrier lines and unresolved aliases
        
        """
        fundamental = (1, 0) if plane == 'x' else (0, 1)
        forbidden = {(0, 0), fundamental}
        if self.position:
            forbidden.add(tuple(-i for i in fundamental))
        if line in forbidden and not (carrier and line == fundamental):
            raise ValueError('RDT: DC and carrier lines do not independently determine an RDT')
        lines = set(forbidden)
        for degree in range(2, order+1):
            for index in self.indices(degree):
                if index[0 if plane == 'x' else 2]:
                    harmonic = self.line(index, plane)
                    lines.add(harmonic)
                    if self.position:
                        lines.add(tuple(-i for i in harmonic))
        others = [other for other in lines if other != line]
        delta = torch.tensor(others, dtype=self.dtype, device=self.device) - torch.tensor(line, dtype=self.dtype, device=self.device)
        distance = ((delta@self.tunes + 0.5).remainder(1.0) - 0.5).abs()
        threshold = max(self.separation/self.length, 16.0*torch.finfo(self.dtype).eps)
        if (distance <= threshold).any():
            raise ValueError('RDT: spectral line aliases or is unresolved from another predicted line')


    def _scale(self,
               powers:tuple) -> torch.Tensor:
        """
        Action-amplitude factor with a guard against missing excitation
        
        """
        scale = self.amplitude[:, 0]**powers[0]*self.amplitude[:, 1]**powers[1]
        if not torch.isfinite(scale).all() or (scale <= torch.finfo(self.dtype).tiny).any():
            raise ValueError('RDT: insufficient excitation for the requested amplitude powers')
        return scale


    def estimate(self,
                 index:tuple) -> dict:
        """
        Estimate one individual RDT from an isolated complex phase-space line

        """
        conjugate = self.conjugate(index)
        index = tuple(index)
        reasons = []
        for candidate in (index, conjugate):
            for plane in ('x', 'y'):
                line = self.line(candidate, plane)
                terms = self.contributors(sum(index), plane, line)
                if len(terms) != 1 or terms[0]['index'] != candidate:
                    continue
                term, = terms
                try:
                    self._check_line(sum(index), plane, line)
                    for axis, (power, harmonic) in enumerate(zip(term['powers'], line)):
                        if power or harmonic:
                            self._check_line(sum(index), 'xy'[axis], (1-axis, axis), carrier=True)
                    scale = self._scale(term['powers'])
                except ValueError as error:
                    reasons.append(str(error))
                    continue
                phase = line[0]*self.phase[:, 0] + line[1]*self.phase[:, 1]
                value = 0.5j*self.coefficient(plane, line)*torch.exp(-1j*phase)/(term['multiplier']*scale)
                if candidate != index:
                    value = value.conj()
                return dict(
                    index=index,
                    value=value,
                    amplitude=value.abs(),
                    phase=value.angle(),
                    plane=plane,
                    line=line,
                    conjugated=candidate != index,
                    powers=term['powers'],
                    leading_order=True
                )
        raise ValueError('; '.join(dict.fromkeys(reasons)) or 'RDT: no independently observable line (detuning or multiple contributors)')


    def combination(self,
                    order:int,
                    plane:str,
                    line:tuple) -> dict:
        """
        Estimate the observable combination at one signed spectral line

        """
        line = tuple(line)
        terms = self.contributors(order, plane, line, position=self.position)
        self._check_line(order, plane, line)
        powers = terms[0]['powers']
        for axis, (power, harmonic) in enumerate(zip(powers, line)):
            if power or harmonic:
                self._check_line(order, 'xy'[axis], (1-axis, axis), carrier=True)
        scale = self._scale(powers)
        phase = line[0]*self.phase[:, 0] + line[1]*self.phase[:, 1]
        factor = 1.0j if self.position else 0.5j
        value = factor*self.coefficient(plane, line)*torch.exp(-1j*phase)/scale
        return dict(
            value=value,
            amplitude=value.abs(),
            phase=value.angle(),
            plane=plane,
            line=line,
            powers=powers,
            terms=terms,
            leading_order=True,
            action_dependent=any(term['powers'] != powers for term in terms)
        )

    def compute(self,
                order:int) -> dict:
        """
        Compute all independent RDTs (complex data) or line combinations (real)

        """
        values, unavailable = {}, {}
        if self.position:
            keys = set()
            for index in self.indices(order):
                for plane, factor in (('x', index[0]), ('y', index[2])):
                    if factor:
                        line = self.line(index, plane)
                        keys.add((plane, line))
                        keys.add((plane, tuple(-i for i in line)))
            for key in sorted(keys):
                try:
                    values[key] = self.combination(order, *key)
                except ValueError as error:
                    unavailable[key] = str(error)
        else:
            for index in self.indices(order, independent=True):
                try:
                    values[index] = self.estimate(index)
                except ValueError as error:
                    unavailable[index] = str(error)
        return dict(order=order, kind='combined' if self.position else 'individual',
                    values=values, unavailable=unavailable)
