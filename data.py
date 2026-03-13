from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

repo_id = "lerobot/svla_so101_pickplace"
metadata = LeRobotDatasetMetadata(repo_id)
camera_key = "observation.images.side"

if camera_key not in metadata.camera_keys:
    raise ValueError(f"{repo_id} available camera keys: {metadata.camera_keys}")

delta_timestamps = {
    camera_key: [-0.2, -0.1, 0.0],
    "action": [0.0, 0.1, 0.2],
}

dataset = LeRobotDataset(repo_id, delta_timestamps=delta_timestamps)
sample = dataset[100]

import ipdb; ipdb.set_trace()
print("camera_keys:", metadata.camera_keys)
print("sample_keys:", sample.keys())
print(f"{camera_key} shape:", sample[camera_key].shape)
