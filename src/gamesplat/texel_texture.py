"""Estimate a piecewise-constant texel lattice from a rectified material chart."""

import cv2
import numpy as np


def texel_axis(image, visible, axis):
    """Find a coherent period and subpixel phase in the chart's color steps."""
    samples = np.moveaxis(image, axis, 0)
    masks = np.moveaxis(visible, axis, 0)
    valid = masks[:-1] & masks[1:]
    difference = np.linalg.norm(np.diff(samples, axis=0), axis=-1)
    if valid.sum() < 16 or difference[valid].mean() < .003:
        return None
    upper = np.quantile(difference[valid], .95)
    step = (np.minimum(difference, upper)*valid).sum(-1)/np.maximum(valid.sum(-1), 1)
    good = valid.sum(-1) >= valid.shape[1]*.3
    windows = np.hanning(len(good))*good
    if windows.sum() < 8:
        return None
    centered = (step-windows@step/windows.sum())*windows
    n = len(samples)
    freqs = np.arange(4., n/3+1e-6, .08)
    frequency = freqs[:, None]*(np.arange(n-1)+.5)[None, :]/n
    spectrum = np.exp(-2j*np.pi*frequency)@centered
    index = np.abs(spectrum).argmax()
    coherence = float(abs(spectrum[index])/max(windows@step, 1e-12))
    if coherence < .12:
        return None
    pitch = float(n/freqs[index])
    phase = float((-np.angle(spectrum[index])*pitch/(2*np.pi)) % pitch)
    return pitch, phase, coherence


def reconstruct_texels(image, visible, *, axes=None):
    """Fit interior texel colors, excluding mixed samples along the texel edges."""
    axes = [texel_axis(image, visible, i) for i in range(2)] if axes is None else axes
    if any(axis is None for axis in axes):
        return None
    y, x = np.mgrid[:image.shape[0], :image.shape[1]]
    dy, dx = ((y-axes[0][1])/axes[0][0], (x-axes[1][1])/axes[1][0])
    origin = np.asarray([int(np.floor(dy.min())), int(np.floor(dx.min()))])-1
    yy, xx = np.floor(dy).astype(int)-origin[0], np.floor(dx).astype(int)-origin[1]
    height, width = yy.max()+2, xx.max()+2
    interior = visible & (abs(dy%1-.5) < .31) & (abs(dx%1-.5) < .31)
    ids = yy*width+xx
    palette = np.zeros((height*width, 3), np.float32)
    known = np.zeros(height*width, bool)
    for identifier in np.unique(ids[interior]):
        values = image[interior & (ids == identifier)]
        if len(values):
            palette[identifier] = np.median(values, axis=0)
            known[identifier] = True

    # Integrate the reconstructed texel pattern over a chart sample instead of
    # taking a nearest-neighbor sample at the center of an antialiased edge.
    sy, sx = (np.mgrid[:4*image.shape[0], :4*image.shape[1]]+.5)/4-.5
    iy = np.floor((sy-axes[0][1])/axes[0][0]).astype(int)-origin[0]
    ix = np.floor((sx-axes[1][1])/axes[1][0]).astype(int)-origin[1]
    address = iy*width+ix
    size = image.shape[1], image.shape[0]
    support = cv2.resize(known[address].astype(np.float32), size, interpolation=cv2.INTER_AREA) > .999
    if support.mean() < .5:
        return None
    rgb = cv2.resize(palette[address], size, interpolation=cv2.INTER_AREA)
    return rgb, support, {"pitch": [a[0] for a in axes], "phase": [a[1] for a in axes],
                          "coherence": [a[2] for a in axes]}
