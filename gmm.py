import numpy as np
from sklearn.mixture import GaussianMixture

def _fit_gmm(losses):
    gmm = GaussianMixture(
        n_components=2,
        random_state=42
    )
    gmm.fit(losses)
    return gmm


def _predict_clean_probability(gmm, losses):
    probabilities = gmm.predict_proba(losses)
    clean_component = np.argmin(gmm.means_)
    clean_probabilities = probabilities[:, clean_component]
    return clean_probabilities



def get_clean_probability(losses):
    
    if not isinstance(losses, np.ndarray): 
        losses = np.array(losses)
    losses = losses.reshape(-1, 1)
    
    if losses.size == 0:
        raise ValueError("Losses array cannot be empty.")

    if not np.isfinite(losses).all():
        raise ValueError("Losses contains NaN or Inf values.")

    losses = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)


    gmm = _fit_gmm(losses)
    clean_probabilities = _predict_clean_probability(gmm, losses)
    
    return clean_probabilities
