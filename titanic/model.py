import torch
import numpy as np
from collections import OrderedDict

model = nn.Sequential(OrderedDict([
    ('input_liner', nn.Linear(1, 10)),
    ('hidden_activation', nn.LeRU()),
    ('output_linear', nn.Linear(10, 1))
]))

