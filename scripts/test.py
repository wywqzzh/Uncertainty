import joblib
import numpy as np
if __name__ == '__main__':
    
    df=joblib.load("../data/explorationEyeTrackDemo_clean.joblib")
    print(np.sum(df["fixation_seq"].apply(lambda x: len(x))))