
from cyberwave import Cyberwave

cw = Cyberwave()

try:
    # 1. Find the SO-101 asset
    assets = cw.assets.search("so101")

    asset = next(
        a for a in assets
        if a.registry_id == "the-robot-studio/so101"
    )

    print("Asset name:", asset.name)
    print("Asset UUID:", asset.uuid)
    print("Registry ID:", asset.registry_id)

    # 2. Reuse the Quickstart Environment
    env_id, created = cw.get_or_create_quickstart_environment()

    print("\nEnvironment UUID:", env_id)
    print("New environment:", created)

    # 3. Check whether a twin already exists
    existing = cw.twins.list(environment_id=env_id)

    twin = next(
        (t for t in existing
         if str(t.asset_uuid) == str(asset.uuid)),
        None
    )

    # 4. Create a twin directly using the asset UUID
    if twin is None:
        twin = cw.twins.create(
            asset_id=asset.uuid,
            environment_id=env_id,
            name="SO101 Research Arm"
        )

    print("\nTwin UUID:", twin.uuid)
    print("Twin name:", twin.name)

    # 5. Access the existing twin
    arm = cw.twin(twin_id=str(twin.uuid))

    print("\nAvailable joints:")
    print(arm.joints.list())

    print("\nCurrent joint states:")
    print(arm.get_joints())

finally:
    cw.disconnect()
