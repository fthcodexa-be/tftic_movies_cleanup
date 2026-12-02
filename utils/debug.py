def pd_info(asset):
    print(f"shape: {asset.shape}")
    print(asset.describe())
    print(asset.head(3))
