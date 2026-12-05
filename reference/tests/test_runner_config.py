import fsspec

import openpi_runner  # noqa: F401  (importing configures downloads)


def test_gcs_downloads_are_anonymous():
    # openpi's buckets are public. Without this, gcsfs picks up any stale gcloud
    # login on the machine and the download fails with "401 Invalid Credentials".
    assert fsspec.config.conf["gs"]["token"] == "anon"
    assert fsspec.config.conf["gcs"]["token"] == "anon"

