"""Measuring the reader on the ten real samples. Nothing here is needed to read a photo.

- ``samples.py``: the sample folders and their photos.
- ``ground_truth.py``: expected JSON per photo, from each sample's DHIS2
  ``dataValues`` export.
- ``scoring.py``: field accuracy, field F1 and GAnTED.
- ``label_map.py``: rebuilds ``dhis2/ri_label_map.json`` from the exports.
"""
