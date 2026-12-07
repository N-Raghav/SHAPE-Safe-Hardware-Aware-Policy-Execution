from cyberwave import Cyberwave
from importlib.metadata import version

print("SDK version:", version("cyberwave"))

cw = Cyberwave()

try:
    for query in ["so101", "so-101", "lerobot"]:
        print(f"\n=== Searching for: {query} ===")

        assets = cw.assets.search(query)

        if not assets:
            print("No assets found.")
            continue

        for asset in assets:
            print("Name:", getattr(asset, "name", "Unknown"))
            print("Registry ID:", getattr(asset, "registry_id", "Unknown"))
            print("-" * 50)

finally:
    cw.disconnect()