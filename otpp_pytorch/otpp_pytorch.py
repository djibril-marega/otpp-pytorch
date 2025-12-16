import numpy as np 
import torch


"""
------------ triangulation-based optimization on projected parameters ------------ 
----- We have 3 values for each parameter: one low value and two high values; this forms a triangle -----
----- The goal is to minimize the objective functions based on the one whose gradient has been computed -----
----- Therefore, the objective is for the objective functions of the two high values to get closer to the objective function of the low value -----
----- And the low value must always tend toward a lower value -----
----- Thus, the objective function of one of the high values must be minimized using gradient computation -----
----- The gradient of the high value is computed using the Lion method -----
----- The other parameters are updated using the computed gradient -----
----- If the objective function of the value whose gradient is computed becomes the lowest one, then another high value takes over -----
----- If the objective functions of the two high values tend to converge, this indicates not only that they are moving in the right direction
      but also that the learning rate is appropriate -----
----- If the two high values diverge from the low value without eventually becoming one of them, then reverse the gradient direction of the high value whose gradient was not computed ----- [NOT YET IMPLEMENTED]
----- And if they oscillate, then reduce the learning rate ----- [NOT YET IMPLEMENTED]
----- And if the low value tends to increase continuously, then reverse the gradient direction ----- [NOT YET IMPLEMENTED]
----- If it oscillates between high and low values, then reduce the learning rate ----- [NOT YET IMPLEMENTED]
----- This will continue until convergence of two of the three values or until a maximum number of iterations is reached -----
#######################################################################################################################################
# An initial gap between parameters is required. Add the gap to the parameters (excluding 1 to avoid overlap), which will be defined as a hyperparameter.
# By default, this will be a small gap, such as 0.01.
# The default input value to compute the gap in the optimizer will be 0.01.
# Therefore, for each type of parameter (weights and biases), we will have a gap of 0 * gap for parameter 1, then 1 * gap for parameter 2, etc.,
# which will be added to the initial parameters to form the 3 values.
#######################################################################################################################################
Steps:
1. Initialize the 3 parameter values (weights and biases) using the computed gap [DONE]
2. Compute the objective function (log-loss + regularization) -> log-loss = loss (cost) function, for the 3 initialized values [DONE]
3. Compute the gradient of the objective function for one of the highest values [DONE]
4. Update the parameters corresponding to the value whose gradient was computed using the computed gradient [DONE]
5. Update the other parameters by correcting them with the computed gradient [DONE]
5. Recompute the objective function with the new parameters [DONE]
6. Repeat steps 3 to 5 until convergence or until a maximum number of iterations is reached [DONE BUT CONVERGENCE NOT IMPLEMENTED]
-----------------------------------------------------
# -> using an optimization method such as Lion or others like Adam, etc.
# NOTE: if momentum is used, the optimizer must be redefined for the parameters each time they are manually updated
"""
"""
Requirements:
- numpy
- torch
"""

# Optimizer by triangulation on parameters projected
class OTPP:
      def __init__(self, X, y, model, base_params, objective_func, optimizer_func, learning_rate=0.1, delta=0.01, stop_steps=10, epsilon=1e-6):
            self.model = model
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)
            self.base_params = base_params
            self.learning_rate = learning_rate
            self.delta = delta
            self.objective_func = objective_func
            self.coeff_computed = None
            self.intercept_computed = None
            self.params_high1 = None
            self.params_high2 = None
            self.params_low = None
            self.optimizer_func = optimizer_func
            self.optimizer_high1 = None
            self.optimizer_high2 = None
            self.obj_low = None 
            self.obj_high1 = None
            self.obj_high2 = None
            self.stop_steps = stop_steps
            self.steps_list_index = 0
            self.epsilon = epsilon
            self.best_params = None
            self.steps_list = [torch.full((1,), float('inf')).clone() for _ in range(self.stop_steps)]
            self.__initializer()
      
      
      def _compute_gradient(self, optimizer, obj_fun):
            optimizer.zero_grad()
            obj_fun.backward()
            optimizer.step()
            return { 'coef_': self.coeff_computed.grad, 'intercept_': self.intercept_computed.grad }
      
      def _manually_step(self, params_to_update, grad):
            with torch.no_grad():
                  for k in params_to_update:
                        params_to_update[k] -= self.learning_rate * grad[k]
            return params_to_update
      
      def __initializer(self):
            try:
                  coefficients = torch.from_numpy(self.base_params['coef_'])
            except TypeError:
                 coefficients = self.base_params['coef_']
            low_coefficients = coefficients #+ (self.delta*0)
            high_coefficients1 = torch.nn.Parameter(coefficients + (self.delta*1))
            high_coefficients2 = torch.nn.Parameter(coefficients + (self.delta*2))

            try:
                  bias = torch.from_numpy(self.base_params['intercept_'])
            except TypeError:
                 bias = self.base_params['intercept_']
            low_intercept = bias #+ (self.delta*0)
            high_intercept1 = torch.nn.Parameter(bias + (self.delta*1))
            high_intercept2 = torch.nn.Parameter(bias + (self.delta*2))
            
            self.optimizer_high1 = self.optimizer_func([high_coefficients1, high_intercept1], lr=self.learning_rate)
            self.optimizer_high2 = self.optimizer_func([high_coefficients2, high_intercept2], lr=self.learning_rate) #optimizer_func
            self.params_high1 = { 'coef_': high_coefficients1, 'intercept_': high_intercept1 }
            self.params_high2 = { 'coef_': high_coefficients2, 'intercept_': high_intercept2 }
            self.params_low = { 'coef_': low_coefficients, 'intercept_': low_intercept }
      
      def run_objectives(self):
            self.obj_low = self.objective_func(self.params_low['coef_'], self.params_low['intercept_'], self.X, self.y)
            self.obj_high1 = self.objective_func(self.params_high1['coef_'], self.params_high1['intercept_'], self.X, self.y)
            self.obj_high2 = self.objective_func(self.params_high2['coef_'], self.params_high2['intercept_'], self.X, self.y)
      
      def is_stop_steps(self, delta_inf=1e-8):
            # --- definition of the convergence condition ---
            # variable for the number of similar steps required to stop (stop_steps) [IN PROGRESS]
            # variable defining the reference rounding, defined as: (current obj - previous obj) / (previous obj + delta_inf) [DONE]
            # delta_inf = (e.g.: 10^-8 = 0.00000001) [DONE]
            # create a list with a length equal to stop_steps [DONE]
            # round the variables according to the reference rounding
            # successively fill the list with the value of the best objective function (the minimum), while storing the current index
            # -> store at current index + 1 unless current index = stop_steps - 1; then store at index = 0
            # if all elements of the list are below the minimum, then return TRUE, otherwise FALSE
            obj_func_n = self._obj_func_minimal()
            self.stop_steps 
            if self.steps_list_index == self.stop_steps:
                self.steps_list_index = 0
            
            self.steps_list[self.steps_list_index] = obj_func_n

            self.steps_list_index +=1
            return torch.std(torch.tensor(self.steps_list), unbiased=False) < self.epsilon
      
      def _obj_func_minimal(self):
           return min([self.obj_low, self.obj_high1, self.obj_high2])
      
      def get_best_params(self):
            if self.obj_low < self.obj_high1 and self.obj_low < self.obj_high2:
                  self.best_params = self.params_low
            elif self.obj_high1 < self.obj_low and self.obj_high1 < self.obj_high2:
                  self.best_params =self.params_high1
            elif self.obj_high2 < self.obj_low and self.obj_high2 < self.obj_high1:
                  self.best_params = self.params_high2

      
      def optimize(self):
            self.run_objectives()
            
            if self.obj_high1 < self.obj_high2:
                  # calculate gradient for high_prams1
                  self.coeff_computed = self.params_high2['coef_']
                  self.intercept_computed = self.params_high2['intercept_']
                  grad = self._compute_gradient(self.optimizer_high2, self.obj_high2)

                  self.params_high1 = { 'coef_': self.params_high1['coef_'], 'intercept_': self.params_high1['intercept_'] }
                  self._manually_step(self.params_high1, grad)
            else:
                  self.coeff_computed = self.params_high1['coef_']
                  self.intercept_computed = self.params_high1['intercept_']
                  grad = self._compute_gradient(self.optimizer_high1, self.obj_high1)

                  self.params_high2 = { 'coef_': self.params_high2['coef_'], 'intercept_': self.params_high2['intercept_'] }
                  self._manually_step(self.params_high2, grad)

            self.params_low = { 'coef_': self.params_low['coef_'], 'intercept_': self.params_low['intercept_'] }
            self._manually_step(self.params_low, grad)
      

