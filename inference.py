import torch
import torch.nn as nn
import timeit
import numpy as np
import argparse
from ruamel.yaml import YAML
import os

# from dataloader import get_dataloaders
# from swin_transformer_v2 import SwinTransformerV2
from dataloader import get_dataloaders
from swin_transformer_v2 import SwinTransformerV2

torch.backends.cudnn.allow_tf32 = False  # default is true
torch.backends.cuda.matmul.allow_tf32 = True  # default is false
torch.manual_seed(5)  # for reproducibility


def copy_large(fv, k, mmap_file, shape, iterations=4):
    """Take multiple iterations to copy from a large array to a memmapped array to save memory consumption."""
    ind = np.round(np.linspace(0, fv.shape[0], iterations + 1)).astype(int)
    for i in range(iterations):
        data_array = np.memmap(
            mmap_file,
            dtype=np.float32,
            mode="r+",
            shape=shape,
        )
        data_array[k, ind[i] : ind[i + 1]] = fv[ind[i] : ind[i + 1]]


class inference:
    def __init__(self, config, args, reuse_mmap=False, data_percentage_range=(90, 100)):
        """
        data_percentage_range: [0,100] corresponds to all the data; [0,50] the first half; [50, 100] the second half
        """
        self.config = config
        self.args = args
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        load_variables = config["in_variables"]
        # load the data array from npy files
        fv = np.load(
            f"{config['inputdir']}/{load_variables[0]}_{config['step_interval_tag']}_{config['years']}.npy",
            mmap_mode="r",
        )  # read shape without loading the file
        start_idx, end_idx = [fv.shape[0] * i // 100 for i in data_percentage_range]
        fv = fv[start_idx:end_idx]
        self.grid_size = (fv.shape[-2], fv.shape[-1])
        if "mmap_file" in config and config["mmap_file"]:
            if not reuse_mmap:
                if os.path.exists(config["mmap_file"]):
                    print("removing old mmap")
                    os.remove(config["mmap_file"])
                data_array = np.memmap(
                    config["mmap_file"],
                    dtype=np.float32,
                    mode="w+",
                    shape=(len(load_variables), *fv.shape),
                )
        else:
            data_array = np.empty([len(load_variables), *fv.shape], dtype=np.float32)
        if "mmap_file" in config and config["mmap_file"] and reuse_mmap:
            pass
        else:
            for k in range(len(load_variables)):
                fv = np.load(
                    f"{config['inputdir']}/{load_variables[k]}_{config['step_interval_tag']}_{config['years']}.npy"
                )
                fv = fv[start_idx:end_idx]
                print("done loading", load_variables[k])
                data_array[k, :] = fv[:]
                # copy_large(fv, k, config["mmap_file"], (len(load_variables), *fv.shape))
        if "mmap_file" in config and config["mmap_file"]:
            data_array = np.memmap(
                config["mmap_file"],
                dtype=np.float32,
                mode="r",
                shape=(len(load_variables), *fv.shape),
            )
        masks = np.empty([len(load_variables), fv.shape[-2], fv.shape[-1]], dtype=bool)
        for k in range(len(load_variables)):
            masks[k] = np.all(data_array[k, :] == 0, axis=0)
        masks = np.invert(masks)
        self.masks = torch.from_numpy(masks).to(device=self.device)
        # add meta data
        date = np.load(
            f"{config['inputdir']}/date_{config['step_interval_tag']}_{config['years']}.npy"
        )
        date = date[start_idx:end_idx]
        self.lat = np.load(
            f"{config['inputdir']}/lat_{config['step_interval_tag']}_{config['years']}.npy"
        )
        self.lon = np.load(
            f"{config['inputdir']}/lon_{config['step_interval_tag']}_{config['years']}.npy"
        )
        print(
            "finished loading data from ",
            date[0].astype("datetime64[h]"),
            "to ",
            date[-1].astype("datetime64[h]"),
        )
        # set up normalization method for each variable
        if "custom_norm" in config and config["custom_norm"]:
            custom_norm = config["custom_norm"]
        else:
            custom_norm = []
        if "history_size" in config:
            self.history_size = config["history_size"]
        else:
            self.history_size = 2
        _, self.test_dataloader, _, _ = get_dataloaders(
            # config["batch_size"],
            1,
            data_array,
            in_channels=[*range(len(config["in_variables"]))],
            out_channels=[*range(len(config["out_variables"]))],
            custom_norm=custom_norm,
            device=self.device,
            # split=(1, 0), # put all data into the train_loader (the first arg returned)
            split=(0.9, 0.1),  # same as training
            history_size=self.history_size,
            masks=self.masks.to("cpu"),
            steps=config["steps"],
            dt=config[
                "inference_dt"
            ],  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
            dates=date,
        )
        print("finished creating test dataset")
        if "loss_weights" in config:
            self.weight = torch.tensor(config["loss_weights"], device=self.device)
            self.num_forcing = len(config["loss_weights"]) - np.nonzero(config["loss_weights"])[0][-1] - 1 # number of forcing variables at the end
        else:
            self.weight = torch.tensor(
                [1] + [0] * (len(config["out_variables"]) - 1), device=self.device
            )
            self.num_forcing = len(config["out_variables"]) - 1
        if self.config["loss"] == "l1_per_var":
            self.criterion = nn.L1Loss(reduction="none")
        if self.config["loss"] == "l1":
            self.criterion = nn.L1Loss()
        if self.config["loss"] == "wmse":
            self.criterion = self.weighted_mse
        if self.config["loss"] == "wmae":
            self.criterion = self.weighted_mae
        self.model = self.get_model()
        self.restore_checkpoint(load_best=True, filepath=self.config["outdir"])
        print("finished loading checkpoint")
        self.model.eval()

    def get_model(self):
        print_model = True
        if "embed_dim" in self.config["parameters"]:
            embed_dim = self.config["parameters"]["embed_dim"]
        else:
            embed_dim = (
                len(self.config["in_variables"])
                * self.config["parameters"]["patch_size"] ** 2
            )
        if "use_checkpoint" in self.config["parameters"]:
            use_checkpoint = self.config["parameters"]["use_checkpoint"]
        else:
            use_checkpoint = False
        model = SwinTransformerV2(
            img_size=self.grid_size,
            in_chans=len(self.config["in_variables"]),
            out_chans=len(self.config["out_variables"]),
            history_size=self.history_size,
            patch_size=self.config["parameters"]["patch_size"],
            embed_dim=embed_dim,
            window_size=self.config["parameters"]["window_size"],
            patch_norm=False,
            drop_path_rate=0.1,
            ape=True,  # absolute position embedding
            depths=tuple(map(int, self.config["parameters"]["depths"].split())),
            num_heads=tuple(len(self.config["in_variables"]) * 2**i for i in range(4)),
            use_checkpoint=use_checkpoint,
        ).to(self.device, dtype=torch.get_default_dtype())
        if print_model:
            from torchinfo import summary

            summary(
                model,
                (
                    1,
                    self.history_size,
                    len(self.config["in_variables"]),
                    self.grid_size[0],
                    self.grid_size[1],
                ),
                device=self.device,
            )
        return model

    def weighted_mse(self, output, target):
        weight = self.weight[None, :, None, None]
        wmse = (weight * (output - target) ** 2).mean()
        return wmse

    def weighted_mae(self, output, target):
        weight = self.weight[None, :, None, None]
        wmae = (weight * torch.abs(output - target)).mean()
        return wmae

    def restore_checkpoint(self, load_best=True, filepath=".", filename="checkpoint"):
        modelfile = filepath + (
            "/model_best.pth.tar" if load_best else "/" + filename + ".pth.tar"
        )
        state = torch.load(modelfile, map_location=self.device, weights_only=False)
        self.current_epoch = state["epoch"]
        if "best_val_metric" in state:
            self.best_val_metric = state["best_val_metric"]
            print(
                "Restoring checkpoint at Epoch %d with the metric %1.2e"
                % (self.current_epoch, self.best_val_metric)
                + (" (best)" if load_best else "")
            )
        nn.modules.utils.consume_prefix_in_state_dict_if_present(
            state["model_state"], "module."
        )
        self.model.load_state_dict(state["model_state"], strict=False)
        if "train_centers" in state and "train_scales" in state:
            self.test_dataloader.dataset.set_centers_scales(
                state["train_centers"], state["train_scales"]
            )

    def predict(self, steps=1):
        pred_time = 0
        pred_loss = []
        with torch.no_grad():
            for i, (input, target, _) in enumerate(self.val_dataloader):
                pred_start = timeit.default_timer()
                input, target = input.to(self.device), target[
                    : target.shape[0] // self.config["steps"]
                ].to(self.device)
                output = self.model(input)
                if self.masks is not None:
                    output, target = (
                        output * self.masks[: output.shape[-3]],
                        target * self.masks[: target.shape[-3]],
                    )
                loss = self.criterion(output, target)
                pred_loss.append(loss.item())
                pred_end = timeit.default_timer()
                pred_time += pred_end - pred_start
                if i == 0 or (i + 1) % self.print_rate == 0:
                    if loss.dim() == 0:  # scalar
                        print(
                            "        Iter %5d | pred loss: %1.2e"
                            % (
                                i + 1,
                                loss.item(),
                            )
                        )
                    else:
                        loss = torch.mean(loss, dim=(0, 1, 3, 4))  # loss per variable
                        print(
                            "        Iter %5d | pred loss:" % (i + 1)
                            + "".join((" %1.2e" % x) for x in loss.cpu().numpy())
                        )
        print(
            "    Total time: %8.3fs | avg loss: %1.2e"
            % (
                pred_time,
                np.mean(pred_loss),
            )
        )
        return pred_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    args = parser.parse_args()

    with open(os.path.abspath(args.yaml_config)) as stream:
        yaml = YAML()
        config = yaml.load(stream)
    infer = inference(config, args)
    infer.predict()
