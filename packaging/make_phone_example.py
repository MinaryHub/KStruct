"""Solve the work bench and save it as the example of the phone app, in both languages:

    uv run python packaging/make_phone_example.py

Writes android/app/src/main/assets/example-ko.ksr and example-en.ksr. They are committed,
so that building the app needs no Python; run this again when the format or the texts of
the result change (tests/test_phone_app.py says when the app can no longer read them)."""

from pathlib import Path

from kstruct import i18n, standards
from kstruct.fem import generate_mesh
from kstruct.fem.carried import analysis_project
from kstruct.fem.static import solve_cases
from kstruct.report.phone import Shown, export_phone
from kstruct.report.summary import summarize
from kstruct.scenes import bench

OUT = Path(__file__).resolve().parents[1] / "android" / "app" / "src" / "main" / "assets"


def main() -> None:
    for language in ("ko", "en"):
        i18n.set_language(language)
        project = bench()
        solved = analysis_project(project)
        mesh = generate_mesh(solved, "coarse")
        materials = standards.part_materials(solved)
        result, *_ = solve_cases(solved, mesh, materials)
        summary = summarize(solved, result, standards.effective_pack(solved))
        path = export_phone(
            OUT / f"example-{language}.ksr",
            project,
            mesh,
            [Shown(result, summary, case=0)],
            materials,
            title=i18n.tr("작업대"),
        )
        print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB, {mesh.n_nodes} nodes")
        print(f"  {summary.headline}")


if __name__ == "__main__":
    main()
