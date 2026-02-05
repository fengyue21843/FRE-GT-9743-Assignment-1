import copy
import numpy as np
from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional

class InterpMethod(Enum):

    PIECEWISE_CONSTANT_LEFT_CONTINUOUS = 'PIECEWISE_CONSTANT_LEFT_CONTINUOUS'
    LINEAR = 'LINEAR'

    @classmethod
    def from_string(cls, value: str) -> 'InterpMethod':
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        try:
            return cls(value.upper())
        except ValueError:
            raise ValueError(f"Invalid token: {value}")

    def to_string(self) -> str:
        return self.value

class ExtrapMethod(Enum):
    
    FLAT = 'FLAT'
    LINEAR = 'LINEAR'

    @classmethod
    def from_string(cls, value: str) -> 'ExtrapMethod':
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        try:
            return cls(value.upper())
        except ValueError:
            raise ValueError(f"Invalid token: {value}")

    def to_string(self) -> str:
        return self.value

class Interpolator1D(ABC):

    def __init__(self,
                 axis1 : np.ndarray, 
                 values : np.ndarray, 
                 interpolation_method : InterpMethod,
                 extrpolation_method : ExtrapMethod) -> None:

        self.axis1_ = axis1
        self.values_ = values
        self.interp_method_ = interpolation_method
        self.extrap_method_ = extrpolation_method
        self.length_ = len(self.axis1)

    @abstractmethod
    def interpolate(self, x : float) -> float:
        pass

    @abstractmethod
    def integrate(self, start_x : float, end_x : float):
        pass

    @abstractmethod
    def gradient_wrt_ordinate(self, x : float):
        pass

    @abstractmethod
    def gradient_of_integrated_value_wrt_ordinate(self, start_x : float, end_x : float):
        pass
    
    @property
    def axis1(self) -> np.ndarray:
        return self.axis1_
    
    @property
    def values(self) -> np.ndarray:
        return self.values_
    
    @property
    def length(self) -> int:
        return self.length_

    @property
    def interp_method(self) -> str:
        return self.interp_method_.to_string()
    
    @property
    def extrap_method(self) -> str:
        return self.extrap_method_.to_string()

class Interpolator1DPCP(Interpolator1D):

    def __init__(self, axis1: np.ndarray, values: np.ndarray, extrpolation_method: ExtrapMethod) -> None:
        super().__init__(axis1, values, InterpMethod.LINEAR, extrpolation_method)
        assert self.extrap_method_ == ExtrapMethod.FLAT

    def interpolate(self, x: float) -> float:
        # Left extrapolation
        if x < self.axis1_[0]:
            return self.values_[0]
        
        # Right extrapolation
        if x >= self.axis1_[-1]:
            return self.values_[-1]
        
        # Right-continuous: [x_i, x_{i+1})
        # searchsorted with side='right' finds first index where x < axis1_[idx]
        idx = np.searchsorted(self.axis1_, x, side='right')
        return self.values_[idx ]
        
    def gradient_wrt_ordinate(self, x : float):
        ### TODO
        n = len(self.values_) 
        grad = np.zeros(n)

        if x < self.axis1_[0]:
            grad[0] = 1.0
            return grad

        if x>= self.axis1_[-1]:
            grad[n - 1] = 1.0
            return grad
        idx = np.searchsorted(self.axis1_, x, side='right')
        grad[idx] = 1.0
        return grad

    def integrate(self, start_x : float, end_x : float):
        ### TODO
        #Handle zero - length interval
        if start_x == end_x:
            return 0.0
        #Handle reversed interval: swap and negate
        if start_x > end_x:
            return -self.integrate(end_x, start_x)
        result = 0.0
        current = start_x

        #Process integration segment by segment
        while current < end_x:
            #Find the value at current position
            value = self.interpolate(current)

            #Find the next knot point after current
            #searchsorted with side = 'right' gives us the index where current < axis1_[idx]
            next_idx = np.searchsorted(self.axis1_, current, side='right')

            if next_idx < len(self.axis1_):
                next_knot = self.axis1_[next_idx]
            
            else:
                #No more knots, integrate to end_x
                next_knot = end_x+1 #Beyond end_x
            
            #Integrate from current to min(next_knot, end_x)
            segment_end = min(next_knot, end_x)
            result += value * (segment_end - current)
            current = segment_end
        return result


    def gradient_of_integrated_value_wrt_ordinate(self, start_x : float, end_x : float):
        ### TODO
        if start_x == end_x:
            return np.zeros(len(self.values_))
        
        if start_x > end_x:
            return -self.gradient_of_integrated_value_wrt_ordinate(end_x, start_x)
        l,u = start_x, end_x
        n = len(self.values_)
        grad = np.zeros(n)

        if l < self.axis1_[0]:
            left_idx = min(u, self.axis1_[0])
            grad[0] += left_idx - l
        
        for i in range(n - 1):
            segment_start = self.axis1_[i]
            segment_end = self.axis1_[i + 1]

            overlap_start = max(l, segment_start)
            overlap_end = min(u, segment_end)

            if overlap_start < overlap_end:
                grad[i+1] += overlap_end - overlap_start

            
        if u > self.axis1_[-1]:
            right_start = max(l, self.axis1_[-1])
            grad[-1] += u - right_start
        
        return grad

class InterpolatorFactory:

    @staticmethod
    def create_1d_interpolator(axis1 : np.ndarray | List, 
                               values : np.ndarray | List, 
                               interpolation_method : InterpMethod,
                               extrpolation_method : ExtrapMethod):


        axis1_ = copy.deepcopy(axis1)
        values_ = copy.deepcopy(values)
        if isinstance(axis1_, list):
            axis1_ = np.array(axis1_)
        if isinstance(values_, list):
            values_ = np.array(values_)
        assert len(axis1_.shape) == 1 and len(values_.shape) == 1
        assert len(axis1_) == len(values_)
        assert np.all(np.diff(axis1_) >= 0)
    
        if interpolation_method == InterpMethod.PIECEWISE_CONSTANT_LEFT_CONTINUOUS:
            return Interpolator1DPCP(axis1_, values_, extrpolation_method)
        else:
            raise Exception('Currently only support PCP interpolation')
