import numpy as np

class ContextDependentDecisionMaking:
    """
    Context-dependent decision making task (Mante et al. 2013).
    Inputs: 2 stimulus modalities, 2 context cues.
    Outputs: 1 decision variable (+1 or -1).
    """
    def __init__(self, seq_len=100, dt=0.1):
        self.seq_len = seq_len
        self.dt = dt

    def generate_batch(self, batch_size):
        inputs = np.zeros((batch_size, self.seq_len, 4))
        outputs = np.zeros((batch_size, self.seq_len, 1))
        
        for i in range(batch_size):
            stim_a = np.random.randn() * 0.5
            stim_b = np.random.randn() * 0.5
            context = np.random.choice([0, 1])
            
            stim_time_start = int(0.2 * self.seq_len)
            stim_time_end = int(0.8 * self.seq_len)
            
            inputs[i, stim_time_start:stim_time_end, 0] = stim_a + np.random.randn(stim_time_end - stim_time_start) * 0.1
            inputs[i, stim_time_start:stim_time_end, 1] = stim_b + np.random.randn(stim_time_end - stim_time_start) * 0.1
            
            if context == 0:
                inputs[i, :, 2] = 1.0
                target = 1.0 if stim_a > 0 else -1.0
            else:
                inputs[i, :, 3] = 1.0
                target = 1.0 if stim_b > 0 else -1.0
                
            outputs[i, stim_time_end:, 0] = target
            
        return inputs, outputs

class DelayMatchToSample:
    def __init__(self, seq_len=100, dt=0.1):
        self.seq_len = seq_len
        self.dt = dt

    def generate_batch(self, batch_size):
        inputs = np.zeros((batch_size, self.seq_len, 2))
        outputs = np.zeros((batch_size, self.seq_len, 1))
        for i in range(batch_size):
            sample = np.random.choice([0, 1])
            test = np.random.choice([0, 1])
            sample_time = int(0.2 * self.seq_len)
            test_time = int(0.8 * self.seq_len)
            inputs[i, sample_time:sample_time+5, sample] = 1.0
            inputs[i, test_time:test_time+5, test] = 1.0
            target = 1.0 if sample == test else -1.0
            outputs[i, test_time+5:, 0] = target
        return inputs, outputs

class PerceptualDecisionMaking:
    """
    Perceptual decision making task.
    Inputs: 1 stimulus modality.
    Outputs: 1 decision variable (+1 or -1).
    """
    def __init__(self, seq_len=100, dt=0.1):
        self.seq_len = seq_len
        self.dt = dt

    def generate_batch(self, batch_size):
        inputs = np.zeros((batch_size, self.seq_len, 1))
        outputs = np.zeros((batch_size, self.seq_len, 1))
        
        for i in range(batch_size):
            stim = np.random.randn() * 0.5
            
            stim_time_start = int(0.2 * self.seq_len)
            stim_time_end = int(0.8 * self.seq_len)
            
            inputs[i, stim_time_start:stim_time_end, 0] = stim + np.random.randn(stim_time_end - stim_time_start) * 0.1
            
            target = 1.0 if stim > 0 else -1.0
            outputs[i, stim_time_end:, 0] = target
            
        return inputs, outputs

class ParametricWorkingMemory:
    """
    Parametric working memory task (Romo et al. 1999).
    Inputs: 1 stimulus modality presented sequentially.
    Outputs: 1 decision variable (+1 or -1).
    """
    def __init__(self, seq_len=100, dt=0.1):
        self.seq_len = seq_len
        self.dt = dt

    def generate_batch(self, batch_size):
        inputs = np.zeros((batch_size, self.seq_len, 1))
        outputs = np.zeros((batch_size, self.seq_len, 1))
        
        for i in range(batch_size):
            stim1 = np.random.uniform(0.1, 1.0)
            stim2 = np.random.uniform(0.1, 1.0)
            
            stim1_start = int(0.2 * self.seq_len)
            stim1_end = int(0.4 * self.seq_len)
            stim2_start = int(0.6 * self.seq_len)
            stim2_end = int(0.8 * self.seq_len)
            
            inputs[i, stim1_start:stim1_end, 0] = stim1 + np.random.randn(stim1_end - stim1_start) * 0.05
            inputs[i, stim2_start:stim2_end, 0] = stim2 + np.random.randn(stim2_end - stim2_start) * 0.05
            
            target = 1.0 if stim1 > stim2 else -1.0
            outputs[i, stim2_end:, 0] = target
            
        return inputs, outputs

class MultiSensoryDecisionMaking:
    """
    Multi-sensory decision making task (Raposo et al. 2012).
    Inputs: 2 stimulus modalities.
    Outputs: 1 decision variable (+1 or -1).
    """
    def __init__(self, seq_len=100, dt=0.1):
        self.seq_len = seq_len
        self.dt = dt

    def generate_batch(self, batch_size):
        inputs = np.zeros((batch_size, self.seq_len, 2))
        outputs = np.zeros((batch_size, self.seq_len, 1))
        
        for i in range(batch_size):
            stim_a = np.random.randn() * 0.5
            stim_b = np.random.randn() * 0.5
            
            stim_time_start = int(0.2 * self.seq_len)
            stim_time_end = int(0.8 * self.seq_len)
            
            inputs[i, stim_time_start:stim_time_end, 0] = stim_a + np.random.randn(stim_time_end - stim_time_start) * 0.1
            inputs[i, stim_time_start:stim_time_end, 1] = stim_b + np.random.randn(stim_time_end - stim_time_start) * 0.1
            
            target = 1.0 if (stim_a + stim_b) > 0 else -1.0
            outputs[i, stim_time_end:, 0] = target
            
        return inputs, outputs