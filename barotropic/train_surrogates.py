"""
LSTM surrogates of the topographic barotropic model. Each maps the state (U, w, T) at one
observation time to the state at the next one (time step 0.1).

  global    trained on the first 80% of the truth record (the training segment), 100 epochs
  regime 1  trained on the first 80% of the segments labelled regime 1, 150 epochs
  regime 2  trained on the first 80% of the segments labelled regime 2, 100 epochs

Writes data/barotropic/lstm_global.pt, lstm_regime0.pt and lstm_regime1.pt.

Usage:  python train_surrogates.py [--only global regime0 regime1]
"""
import argparse
import os

import numpy as np

import config as C
from topobaro_model import LSTMTrainer

EPOCHS = {'global': 100, 'regime0': 150, 'regime1': 100}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', default=list(EPOCHS), choices=list(EPOCHS))
    a = ap.parse_args()
    for name in a.only:
        if name == 'global':
            trainer = LSTMTrainer(data_path=os.path.join(C.DATA, 'data_topobaro.npz'), seq_len=1, num_epochs=EPOCHS[name])
        else:
            r = int(name[-1])
            reg = np.load(os.path.join(C.DATA, 'regime_data.npz'), allow_pickle=True)
            segments, slices = reg['segments_by_regime'].item()[r], reg['slices_by_regime'].item()[r]
            n80 = int(0.8 * len(slices))
            last = max(e for (_, e) in segments[:n80]) + C.L_WINDOW - 2     # last observation time used for training
            assert last < C.TRAIN_SIZE, 'training segments must end before the test segment'
            trainer = LSTMTrainer(piecewise=True, data_segments=slices, seq_len=1, num_epochs=EPOCHS[name])
        trainer.train(plot=False, save_dir_model=os.path.join(C.DATA, f'lstm_{name}.pt'),
                      save_dir_loss=os.path.join(C.DATA, f'lstm_{name}_train_losses.npy'))
        trainer.test()
