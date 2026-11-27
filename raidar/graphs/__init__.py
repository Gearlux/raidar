"""Flow graphs raidar ships: a detector run on one record, ready to be written as a model package.

``torchvision_detector.model.yaml`` — the picture made into the tensor the detector takes, the detector, and
its boxes on the stored picture; beside them the entries an analysis reads (a feature map, and the frame the
network saw the picture in). ``examples/package_torchvision.yaml`` writes it as a package with its stages.
"""
