"""在套件根目錄執行 python3 Validation/validate-kernel.py，需 Swift、Python 3 和 R。"""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def reference(x, y, t, kernel, width):
    distances = [abs(v - t) for v in x]
    k = 12 if width == "nearest" else math.ceil(0.75 * len(x))
    h = 0.75 if width == "fixed" else sorted(distances)[k - 1]
    u = [d / h for d in distances]
    if kernel == "gaussian":
        weights = [math.exp(-v*v/2) for v in u]
    elif kernel == "uniform":
        weights = [int(v <= 1) for v in u]
    else:
        weights = [max(0, 1-v**3)**3 for v in u]
    mass = math.fsum(weights)
    return (math.fsum(v*w for v, w in zip(y, weights)) / mass, h,
            sum(w > 0 for w in weights), mass*mass / math.fsum(w*w for w in weights))


def validate(folder):
    points = read_rows(folder / "kernel.csv")
    loo = read_rows(folder / "loo.csv")
    data = read_rows(folder / "input.csv")
    x, y = ([float(row[col]) for row in data] for col in ("x", "y"))
    curves = read_rows(folder / "curves.csv")
    assert (len(points), len(loo), len(x), len(curves)) == (729, 288, 32, 81)
    results = (folder / "Swift.txt").read_text().splitlines()
    iterator = iter(results)
    comparisons = []

    def fetch(tag, size):
        code, *numbers = next(iterator).split()
        assert code == tag and len(numbers) == size
        return [float(z) for z in numbers]

    def check(label, actual, expected, tol=1e-12):
        error = abs(actual-expected)
        limit = tol * max(1, abs(expected))
        if not (math.isfinite(actual) and error <= limit):
            raise ValueError((label, actual, expected, error, limit))
        comparisons.append([label, actual, expected, error, limit])

    for kernel in ("gaussian", "uniform", "tricube"):
        for width in ("fixed", "nearest", "fraction"):
            def selected(rows):
                return [q for q in rows if (q["kernel"], q["width"]) == (kernel, width)]

            filters = selected(points)
            held = selected(loo)
            assert len(filters) == 81 and len(held) == len(x)
            for r in filters:
                t = float(r["at"])
                expected = reference(x, y, t, kernel, width)
                estimates = fetch("point", 4)
                for j, metric in enumerate(("estimate", "bandwidth", "contributing", "effective")):
                    label = f"{kernel}/{width} x={t} {metric}"
                    tol = 0 if metric == "contributing" else 1e-12
                    check(label + " R", estimates[j], float(r[metric]), tol)
                    check(label + " Python", estimates[j], expected[j], tol)
            loss = []
            for i, r in enumerate(held):
                assert int(r["row"]) == i+1
                predicted, = fetch("loo", 1)
                refit = reference(x[:i]+x[i+1:], y[:i]+y[i+1:], x[i], kernel, width)[0]
                label = f"{kernel}/{width} LOO {i+1}"
                check(label + " R", predicted, float(r["prediction"]))
                check(label + " Python", predicted, refit)
                loss.append((refit-y[i])**2)
            check(f"{kernel}/{width} SSE", fetch("loss", 1)[0], math.fsum(loss))
    for r in curves:
        t, mean, local, linear, quadratic, robust = fetch("curve", 6)
        assert t == float(r["at"])
        for metric, value in (("kernel", mean), ("linear", linear), ("quadratic", quadratic), ("robust", robust)):
            check(f"x={t} {metric} R", value, float(r[metric]))
        check(f"x={t} local-linear vs LOESS", local, linear)
    assert next(iterator, None) is None
    with (folder / "checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["check", "Swift", "reference", "absolute_error", "tolerance"])
        writer.writerows(comparisons)
    print(f"通過 {len(comparisons)} 筆對照，最大絕對差 {max(r[3] for r in comparisons):.4g}")


def run(folder):
    folder.mkdir(exist_ok=True, parents=True)
    subprocess.run(["Rscript", "--vanilla", "Validation/kernel-loess.R", folder], cwd=ROOT, check=True)
    subprocess.run(["swift", "build", "-c", "release", "-j", "2"], cwd=ROOT, check=True)
    build = Path(subprocess.check_output(["swift", "build", "-c", "release", "--show-bin-path"],
                                         text=True, cwd=ROOT).strip())
    objects = sorted(build.glob("StatSwift*.o"))
    if not objects:
        objects = sorted(build.glob("StatSwift*.build/*.swift.o"))
    exe = folder / "kernel-loess"
    subprocess.run(["swiftc", "-O", "-I", build, "-I", build/"Modules", "Validation/KernelLoess.swift",
                    *objects, "-o", exe], cwd=ROOT, check=True)
    with (folder / "Swift.txt").open("w", encoding="utf-8") as stream:
        subprocess.run([exe, folder / "input.csv"], cwd=ROOT, stdout=stream, check=True)
    validate(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="保留參考值和逐筆核對結果的目錄")
    args = parser.parse_args()
    if args.out:
        run(args.out.resolve())
    else:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp))
