
from cyberwave import Cyberwave
from pprint import pprint

TWIN_ID = "786befb5-c855-48ac-87e2-fb3752777af2"

cw = Cyberwave()

try:
    arm = cw.twin(twin_id=TWIN_ID)

    print("\n=== Available joints ===")
    joints = arm.joints.list()

    for i, joint in enumerate(joints):
        print(f"{i+1}. {joint}")

    print("\n=== Current joint positions ===")
    pprint(arm.get_joints())

    print("\n=== Available joint interface methods ===")
    pprint([
        method for method in dir(arm.joints)
        if not method.startswith("_")
    ])

finally:
    cw.disconnect()
