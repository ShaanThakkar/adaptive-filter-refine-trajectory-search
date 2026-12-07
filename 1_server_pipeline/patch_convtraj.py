"""Step 2: small fixes to ConvTraj so it runs on our data and our server.
   python patch_convtraj.py      (safe to run twice)
Only data loading / saving changes. The model, loss and training are untouched.
Same patches as the Week-1 Colab notebook."""
import pathlib
from config import CONVTRAJ_DIR


def patch(rel, old, new, marker):
    p = pathlib.Path(CONVTRAJ_DIR) / rel
    s = p.read_text()
    if marker in s:
        print("already patched:", rel, marker); return
    if old not in s:
        raise RuntimeError(f"Could not find the code to patch in {rel}: {old[:70]!r}")
    p.write_text(s.replace(old, new, 1))
    print("patched", rel, "-", marker)

# 1. read the 3000/1000/6000 split from split.json (original hardcodes the authors' datasets)
patch("tools/function.py", "def set_dataset(root_read_path):\n",
      "def set_dataset(root_read_path):\n"
      "    # [csc8713-split] read split sizes from split.json when present\n"
      "    import os, json\n"
      "    _split_path = os.path.join(root_read_path, \"split.json\")\n"
      "    if os.path.exists(_split_path):\n"
      "        _s = json.load(open(_split_path))\n"
      "        return _s[\"train_set\"], _s[\"query_set\"], _s[\"base_set\"]\n", "[csc8713-split]")

# 2. always use the ConvTraj network (ShortCutCNN) for our folder names
patch("tools/function.py",
      'if ("CNN" in my_dict["network_type"]) and ("0_porto_all" in my_dict["root_read_path"]):',
      'if ("CNN" in my_dict["network_type"]) and ("Test_porto" not in my_dict["root_read_path"]):',
      '("Test_porto" not in my_dict["root_read_path"])')

# 3. trip images as one float32 array (Python lists run out of memory)
patch("tools/pre_rep.py", "def image_encode(x_list, y_list, x_num_classes, y_num_classes):",
      "# [csc8713-image] float32 numpy array instead of nested Python lists\n"
      "def image_encode(x_list, y_list, x_num_classes, y_num_classes):\n"
      "    images = np.zeros((len(x_list), x_num_classes, y_num_classes), dtype=np.float32)\n"
      "    for i in range(len(x_list)):\n"
      "        images[i, np.asarray(x_list[i], dtype=np.int64), np.asarray(y_list[i], dtype=np.int64)] = 1.0\n"
      "    return images\n\n"
      "def _original_image_encode(x_list, y_list, x_num_classes, y_num_classes):", "[csc8713-image]")

# 4. grid cell size from the environment (so images stay <= 256 x 256)
patch("tools/grid.py", "GRID_SIZE = 0.002",
      "import os as _os\nGRID_SIZE = float(_os.environ.get(\"CONVTRAJ_GRID_SIZE\", \"0.002\"))  # [csc8713-grid]",
      "[csc8713-grid]")

# 5. embed in chunks of 2,048 (original assumes > 10,240 trips)
patch("mynn/Traj_KNN.py", "begin_pos, end_pos = 0, 10240",
      "begin_pos, end_pos = 0, min(2048, len(self.traj_list))  # [csc8713-chunk]", "[csc8713-chunk]")
patch("mynn/Traj_KNN.py", "end_pos += 10240", "end_pos += 2048  # [csc8713-chunk2]", "[csc8713-chunk2]")

# 6. load the trained model on the right device
patch("mynn/Traj_KNN.py", "my_net.load_state_dict(torch.load(model_path))",
      "my_net.load_state_dict(torch.load(model_path, map_location=self.my_config.my_dict[\"device\"]))  # [csc8713-load]",
      "[csc8713-load]")

# 7. save the embeddings of all trips to emb_<run>.npy
patch("mynn/Traj_KNN.py", "        print(\"Total inference time: \", total_time)\n",
      "        print(\"Total inference time: \", total_time)\n"
      "        _emb_path = self.my_config.my_dict[\"root_write_path\"] + \"/emb_\" + self.my_config.my_dict[\"train_flag\"] + \".npy\"  # [csc8713-save]\n"
      "        np.save(_emb_path, total_embeddings_list.astype(np.float32))\n"
      "        print(\"Saved embeddings to\", _emb_path)\n", "[csc8713-save]")
print("ConvTraj code is ready.")
