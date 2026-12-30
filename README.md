# Image Compression and Facial Recognition with SVD

Compression is intelligence, and we see two applications of this with Singular Value Decompesition:

- **Image compression:** a colour photo reduced to **20% of its original storage** with 5.7% error.
- **Facial recognition:** 200 unseen photos of 40 people identified with **93% accuracy**, using only 20 numbers per face.

![A photo losing detail as singular values are removed, then regaining it](ImageCompression/results/svd_compression.gif)

*The photo rebuilt from fewer and fewer singular values, down to 2 per colour channel, then slowly restored.*

## Image compression

Each colour channel of an image is a matrix that the SVD splits into simple layers, ordered from most to least important. Keeping only the first *k* layers (the "rank") gives a smaller, approximate version of the image.

### Side by side

![The original photo beside versions rebuilt at ranks 2, 5, 10, 20, 50 and 100](ImageCompression/results/compression_comparison.png)

### Storage and error

The original is 605 × 418 pixels with 3 colour channels, or 758,670 values.

| Rank (*k*) | Values stored | Share of original | Times smaller | Error |
|---:|---:|---:|---:|---:|
| Original | 758,670 | 100% | 1× | 0% |
| 100 | 307,200 | 40.5% | 2.5× | 3.7% |
| **50** | **153,600** | **20.2%** | **4.9×** | **5.7%** |
| 20 | 61,440 | 8.1% | 12.3× | 9.1% |
| 10 | 30,720 | 4.0% | 24.7× | 13.3% |
| 5 | 15,360 | 2.0% | 49.4× | 19.5% |
| 2 | 6,144 | 0.8% | 123.5× | 28.5% |

Rank 50 is a good balance: it looks close to the original at about a fifth of the storage. By rank 10 the face is still recognisable, but fine detail is gone.

![Storage rising steadily with rank while error drops sharply and then levels off](ImageCompression/results/storage_vs_error.png)

Storage grows in a straight line with rank, while most of the error disappears within the first few dozen singular values. From rank 247 up, the SVD takes more values than the original image, so it no longer saves anything.

*Storage counts the numbers kept, not file size on disk. Error is the relative Frobenius norm of the difference from the original.*

## Facial recognition

The SVD of a set of face photos produces "eigenfaces": patterns that capture how faces differ from the average face. Each photo is reduced from 10,304 pixels to a weight for each eigenface, and a new photo is matched to the training photo with the closest weights.

![The first 20 eigenfaces](ImageCompression/results/eigenfaces.png)

### Accuracy

The dataset has 40 people with 10 photos each. Half of each person's photos were used for training and the other half for testing. Guessing at random would be right 2.5% of the time.

| Eigenfaces | Variance captured | Correct | Accuracy |
|---:|---:|---:|---:|
| 5 | 48.7% | 166 / 200 | 83% |
| 10 | 61.2% | 184 / 200 | 92% |
| **20 (default)** | **71.9%** | **186 / 200** | **93%** |
| 50 | 84.8% | 190 / 200 | 95% |
| 100 | 93.4% | 188 / 200 | 94% |
| 200 | 100% | 188 / 200 | 94% |

Accuracy levels off quickly: going beyond 20 eigenfaces adds at most two percentage points.

### Sample matches

![Six test faces above their closest training matches, five correct and one incorrect](ImageCompression/results/matches.png)

*Top: unseen test photos. Bottom: the closest training photo. The last pair is a mistake, where person 40 was matched to person 5.*

## Running it

```bash
pip install numpy pillow matplotlib
python ImageCompression/image_compression.py
python ImageCompression/facial_recognition.py
```

The figures are saved to `ImageCompression/results/`. Some options to try:

```bash
# Compress your own image at chosen ranks
python ImageCompression/image_compression.py --image photo.png --ranks 5 20 80

# Use more eigenfaces
python ImageCompression/facial_recognition.py --components 50
```

## Credits

Face photos are from the ORL Database of Faces, Olivetti Research Laboratory, Cambridge:

> F. Samaria and A. Harter, "Parameterisation of a stochastic model for human face identification," *2nd IEEE Workshop on Applications of Computer Vision*, Sarasota, Florida, December 1994.
