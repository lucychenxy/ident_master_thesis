import json
import os
import matplotlib.pyplot as plt


resultsType = "2d"
base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Studies")
fn = "results_2d_2023-06-23_15:08:51.json"
save_file = os.path.join(base_path, fn)

with open(save_file, "r") as dataFile:
    results = json.load(dataFile)

robots_ids = results["robot_ids"]
resolutions = results["resolutions"]
slices = results["slices"]
sample_sizes = results["sample_sizes"]

if resultsType == "3d":
    cov_by_sample_size_at_resolution = {}

    for resolution in resolutions:
        cov_by_sample_size_at_resolution[resolution] = {}
        for s in sample_sizes:
            cov_by_sample_size_at_resolution[resolution][s] = []
        for rob_id in robots_ids:
            resResults = results['data'][rob_id][resolution]
            for slc_nr in slices:
                for samp_size in sample_sizes:
                    cov_by_sample_size_at_resolution[resolution][samp_size].append(resResults[slc_nr]["fk"][samp_size]["coverage"])
    print(cov_by_sample_size_at_resolution)

elif resultsType == "2d":
    # by sample size
    points_by_resolution_and_sample_size = {}
    for res in resolutions:
        points_by_resolution_and_sample_size[res] = {}
        for s in sample_sizes:
            points_by_resolution_and_sample_size[res][s] = []

    for rob_id in robots_ids:
        for resolution in resolutions:
            for sample_size in sample_sizes:
                dp = results["data"][rob_id][resolution]["fk"][sample_size]
                points_by_resolution_and_sample_size[resolution][sample_size].append(dp["cnt"])

    print(points_by_resolution_and_sample_size)
    for res in resolutions:
        pltData = {
            "x": [],
            "h": []
        }
        for s_cnt in sample_sizes:
            pltData['x'].append(s_cnt)
            pltData['h'].append(sum(points_by_resolution_and_sample_size[res][s_cnt]))
        print(pltData)
        fig, ax = plt.subplots()
        ax.bar(pltData['x'], pltData['h'])
        ax.set_title(f"Accumulated datapoints at {res} by sample size")
        ax.set_xlabel("sample size")
        ax.set_ylabel("data points")
        plt.show()