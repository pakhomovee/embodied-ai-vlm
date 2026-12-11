# Hydra configuration

Compose `gallery` or `render_lift` from the repository’s [configs directory](../../configs). Both select `setup: track1`. Its defaults place the object catalogue under `setup.objects`, follower settings under `setup.arm`, lighting and physics under `setup.scene`, and camera hardware under `setup.cameras.rig`. The two commands share measurements, geometry and calibration. Portrait composition and Lift reset settings belong to their respective commands.

```sh
uv run --locked python scripts/render_lift.py seed=3 setup.arm.right_open_pct=30
uv run --locked python scripts/gallery.py 'setup.objects.catalog.red_cube.size_cm=[4,4,4]'
```

Hydra overrides apply to one invocation. Quote shell arguments containing brackets. Relative render outputs resolve from the working directory. Legacy command flags such as `--output` take precedence. Edit a value in its source YAML to change the default for all consumers. The [simulation index](../simulation/README.md) links each group to its parameter reference and drawing.

Drawings are orthographic, with arrows terminating on the measured faces or datums. Each sheet gives the Hydra prefix. Units follow the key suffix. Unit conversion, quaternion algebra, index arithmetic and the measured expectations in geometry tests stay in code. The bundled URDF, calibration evidence and console are course inputs.
