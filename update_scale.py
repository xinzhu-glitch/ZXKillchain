import json

with open("scenario_scale_config.json", "r") as f:
    config = json.load(f)

p4_scene = config["phase4"]
for key, new_val in [
    ("m1", 100),
    ("m2", 12),
    ("m3", 120),
    ("blue_targets", 80), # 15->80
    ("red_targets", 25),  # 4->25
    ("total_steps", 12),
    ("strike_ammo_init", 8),
    ("key_assets_init", 20)
]:
    p4_scene[f"_original_{key}"] = p4_scene[key]
    p4_scene[key] = new_val

p4_alg = config["algorithms"]["phase4"]
for key, new_val in [
    ("n_wolves", 64),
    ("n_iter", 100)
]:
    p4_alg[f"_original_{key}"] = p4_alg[key]
    p4_alg[key] = new_val

with open("scenario_scale_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("Updated config")
