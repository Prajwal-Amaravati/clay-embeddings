"""
Lightweight pipeline validation - tests data fetching and similarity logic
without requiring the Clay checkpoint download (3.6GB).

Run this first to verify your environment and data access work.
"""

import numpy as np
import sys

try:
    import pystac_client
    import planetary_computer
    import stackstac
except ImportError:
    print("Install: pip install pystac-client planetary-computer stackstac rioxarray")
    sys.exit(1)

from sklearn.metrics.pairwise import cosine_similarity


BBOX = [77.55, 12.93, 77.65, 13.03]  # Bangalore region
TIME_RANGE = "2024-01-01/2024-03-31"
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
PATCH_SIZE = 256


def test_data_fetch():
    """Test that we can fetch Sentinel-2 data from Planetary Computer."""
    print("1. Testing STAC data fetch...")

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=BBOX,
        datetime=TIME_RANGE,
        query={"eo:cloud_cover": {"lt": 10}},
    )

    items = list(search.items())
    print(f"   Found {len(items)} scenes")
    assert len(items) > 0, "No scenes found"

    item = items[0]
    print(f"   Using: {item.id} ({item.datetime})")

    stack = stackstac.stack(
        [item],
        assets=S2_BANDS,
        resolution=10,
        bounds_latlon=BBOX,
        dtype="float64",
        rescale=False,
        epsg=32643,  # UTM zone 43N for Bangalore
    )

    data = stack.compute()
    image = data.values[0]
    print(f"   Image shape: {image.shape} (bands, height, width)")
    assert image.shape[0] == 10, f"Expected 10 bands, got {image.shape[0]}"
    print("   PASS: Data fetch works\n")
    return image


def test_patch_extraction(image):
    """Test patch extraction."""
    print("2. Testing patch extraction...")
    bands, h, w = image.shape
    patches = []
    coords = []

    for i in range(h // PATCH_SIZE):
        for j in range(w // PATCH_SIZE):
            patch = image[:, i*PATCH_SIZE:(i+1)*PATCH_SIZE, j*PATCH_SIZE:(j+1)*PATCH_SIZE]
            if not np.isnan(patch).any() and patch.std() > 0:
                patches.append(patch)
                coords.append((i, j))

    print(f"   Extracted {len(patches)} valid patches")
    assert len(patches) >= 2, "Need at least 2 patches"
    print("   PASS: Patch extraction works\n")
    return patches, coords


def test_cosine_similarity(patches, coords):
    """Test cosine similarity with mock embeddings (simulating Clay output)."""
    print("3. Testing cosine similarity with simulated embeddings...")

    n = min(len(patches), 16)
    patches = patches[:n]
    coords = coords[:n]

    # Simulate 1024-dim embeddings using patch statistics as a proxy
    embeddings = []
    for patch in patches:
        band_means = patch.mean(axis=(1, 2))
        band_stds = patch.std(axis=(1, 2))
        # Create a pseudo-embedding by repeating stats to fill 1024 dims
        features = np.concatenate([band_means, band_stds])
        repeated = np.tile(features, 1024 // len(features) + 1)[:1024]
        # Add some spatial structure noise
        embeddings.append(repeated + np.random.randn(1024) * 0.01)

    embeddings = np.array(embeddings)
    print(f"   Simulated embeddings shape: {embeddings.shape}")

    sim_matrix = cosine_similarity(embeddings)
    upper_tri = sim_matrix[np.triu_indices(n, k=1)]

    print(f"   Similarity range: [{upper_tri.min():.4f}, {upper_tri.max():.4f}]")
    print(f"   Mean similarity: {upper_tri.mean():.4f}")

    # Validate spatial coherence
    adjacent_sims = []
    distant_sims = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = abs(coords[i][0] - coords[j][0]) + abs(coords[i][1] - coords[j][1])
            if dist == 1:
                adjacent_sims.append(sim_matrix[i, j])
            elif dist >= 4:
                distant_sims.append(sim_matrix[i, j])

    if adjacent_sims and distant_sims:
        print(f"   Adjacent pairs mean: {np.mean(adjacent_sims):.4f}")
        print(f"   Distant pairs mean:  {np.mean(distant_sims):.4f}")

    # Self-similarity must be 1.0
    diag = np.diag(sim_matrix)
    assert np.allclose(diag, 1.0, atol=1e-5), "Self-similarity should be 1.0"
    print("   PASS: Cosine similarity computation works\n")

    return sim_matrix


def test_clay_import():
    """Test that Clay model can be imported."""
    print("4. Testing Clay model import...")
    try:
        from claymodel.module import ClayMAEModule
        print("   PASS: claymodel package available")
        return True
    except ImportError:
        print("   SKIP: claymodel not installed")
        print("   Install with: pip install git+https://github.com/Clay-foundation/model.git")
        return False


def main():
    print("=" * 60)
    print("Pipeline Validation (no checkpoint required)")
    print("=" * 60 + "\n")

    image = test_data_fetch()
    patches, coords = test_patch_extraction(image)
    test_cosine_similarity(patches, coords)
    clay_available = test_clay_import()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("  Data fetch:        PASS")
    print("  Patch extraction:  PASS")
    print("  Cosine similarity: PASS")
    print(f"  Clay model:        {'PASS' if clay_available else 'NOT INSTALLED'}")

    if clay_available:
        print("\nAll checks passed! Run the full pipeline:")
        print("  python run_clay_embeddings.py")
    else:
        print("\nInstall Clay model, then download the checkpoint:")
        print("  pip install git+https://github.com/Clay-foundation/model.git")
        print("  wget https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt")
        print("  python run_clay_embeddings.py")


if __name__ == "__main__":
    main()
