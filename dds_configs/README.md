# dds_configs
`cyclonedds_local.xml`: the CycloneDDS config for every container on one host (sim, perception; MoveIt inherits it).
tools/run.sh passes it as `CYCLONEDDS_URI=file:///demo/dds_configs/cyclonedds_local.xml` (repo mounted at /demo) with
`ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT` so the XML alone decides. The real rig (LAN) uses real_rig/cyclone_lan.xml.
