
import os
from cyberwave import Cyberwave

ENV_ID = "ed873368-fe72-4168-bea8-968fb8ff3e2e"
TWIN_ID = "786befb5-c855-48ac-87e2-fb3752777af2"

cw = Cyberwave()

try:
    print("=== Workspace configuration ===")
    print("Workspace ID:", os.getenv("CYBERWAVE_WORKSPACE_ID"))
    print("Environment ID:", os.getenv("CYBERWAVE_ENVIRONMENT_ID"))

    print("\n=== Available workspaces ===")
    for ws in cw.workspaces.list():
        print("Name:", ws.name)
        print("UUID:", ws.uuid)
        print("Slug:", getattr(ws, "slug", None))
        print()

    print("=== Twins in environment ===")
    twins = cw.twins.list(environment_id=ENV_ID)

    target = None

    for twin in twins:
        print("Name:", twin.name)
        print("UUID:", twin.uuid)
        print("Slug:", getattr(twin, "slug", None))
        print("Unified slug:", getattr(twin, "unified_slug", None))
        print()

        if str(twin.uuid) == TWIN_ID:
            target = twin

    print("Target twin found in list:", target is not None)

    print("\n=== Direct UUID lookup ===")
    try:
        twin = cw.twins.get_raw(TWIN_ID)
        print("SUCCESS:", twin.name)
    except Exception as e:
        print("FAILED:", type(e).__name__)
        print("Status:", getattr(e, "status_code", None))

    if target is not None:
        slug = (
            getattr(target, "unified_slug", None)
            or getattr(target, "slug", None)
        )

        if slug and "/" in slug:
            print("\n=== Canonical slug lookup ===")
            print("Slug:", slug)

            result = cw.twins.get_by_slug(slug)
            print("Found:", result is not None)

finally:
    cw.disconnect()
