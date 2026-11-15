import numpy as np
from ..autograd import Tensor

from typing import Iterator, Optional, List, Sized, Union, Iterable, Any



class Dataset:
    r"""An abstract class representing a `Dataset`.

    All subclasses should overwrite :meth:`__getitem__`, supporting fetching a
    data sample for a given key. Subclasses must also overwrite
    :meth:`__len__`, which is expected to return the size of the dataset.
    """

    def __init__(self, transforms: Optional[List] = None):
        self.transforms = transforms

    def __getitem__(self, index) -> object:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
    
    def apply_transforms(self, x):
        if self.transforms is not None:
            # apply the transforms
            for tform in self.transforms:
                x = tform(x)
        return x


class DataLoader:
    r"""
    Data loader. Combines a dataset and a sampler, and provides an iterable over
    the given dataset.
    Args:
        dataset (Dataset): dataset from which to load the data.
        batch_size (int, optional): how many samples per batch to load
            (default: ``1``).
        shuffle (bool, optional): set to ``True`` to have the data reshuffled
            at every epoch (default: ``False``).
     """
    dataset: Dataset
    batch_size: Optional[int]

    def __init__(
        self,
        dataset: Dataset,
        batch_size: Optional[int] = 1,
        shuffle: bool = False,
    ):

        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.dataset = dataset 
        self.shuffle = shuffle 
        if batch_size is None: 
          batch_size = len(dataset) 
        if batch_size <= 0: 
          raise ValueError("batch_size must be positive") 
        self.batch_size = batch_size 
        self.ordering = None 
        self.batch_idx = 0

    def __iter__(self):
        ### BEGIN YOUR SOLUTION
        indices = np.arange(len(self.dataset)) 
        if self.shuffle: 
          np.random.shuffle(indices) 
        self.ordering = np.array_split( indices, range(self.batch_size, len(self.dataset), self.batch_size), ) 
        self.batch_idx = 0 
        return self
         
        ### END YOUR SOLUTION
       

    def __next__(self):
        ### BEGIN YOUR SOLUTION
        if self.ordering is None or self.batch_idx >= len(self.ordering): 
          raise StopIteration 
        # Get indices for the current batch 
        indices = self.ordering[self.batch_idx] 
        self.batch_idx += 1 
        # Fetch samples 
        samples = [self.dataset[int(i)] for i in indices]
        batch = list(zip(*samples)) 
        result = tuple( Tensor(np.array(field)) for field in batch ) 
        return result
        ### END YOUR SOLUTION

