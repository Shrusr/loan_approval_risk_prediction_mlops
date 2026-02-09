
import os
import yaml
from dateutil import parser
from src.data_utils import load_historical, compute_features


def main():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    paths = params["paths"]
    windows = params["windows"]
    ref_date_cfg = params.get("reference_date")

    apps, labels = load_historical(paths["applications"], paths["labels"])

    if ref_date_cfg:
        reference_date = parser.parse(ref_date_cfg)
    else:
        reference_date = apps["application_date"].max()

    feats = compute_features(apps, reference_date, windows)
    train_df = feats.merge(labels, on="applicant_id", how="inner")

    os.makedirs(os.path.dirname(paths["offline_features"]), exist_ok=True)
    train_df.to_csv(paths["offline_features"], index=False)
    print(f"Wrote offline features to {paths['offline_features']} with shape {train_df.shape}")
    print(train_df.head())


if __name__ == "__main__":
    main()
