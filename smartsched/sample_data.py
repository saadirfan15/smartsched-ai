"""
Deterministic generator for the sample datasets in data/.

    python -m smartsched.sample_data          # (re)writes data/sample_*.json

The data imitates a Pakistani university CS department: BSCS / BSSE sections,
semester-wise courses (AI Theory, AI Lab, DAA, Information Security, DevOps,
Mobile App Dev, Technopreneurship, ...), lecture rooms Room-101.. and labs
Lab-1.., and (fictional) teachers with unavailable and preferred slots.
"""
from __future__ import annotations

import random
from pathlib import Path

from .loader import save_json
from .models import LAB, LECTURE, Course, Problem, Room, Section, Slot, Teacher, TimeGrid

# (code, title, type) per semester
CATALOG: dict[int, list[tuple[str, str, str]]] = {
    2: [
        ("CS-121", "Object Oriented Programming", LECTURE),
        ("CS-121L", "OOP Lab", LAB),
        ("CS-123", "Discrete Structures", LECTURE),
        ("MT-102", "Calculus & Analytical Geometry", LECTURE),
        ("EE-127", "Digital Logic Design", LECTURE),
        ("EE-127L", "DLD Lab", LAB),
        ("HU-110", "Communication & Presentation Skills", LECTURE),
        ("HU-112", "Islamic Studies", LECTURE),
    ],
    4: [
        ("CS-221", "Data Structures", LECTURE),
        ("CS-221L", "Data Structures Lab", LAB),
        ("CS-223", "Database Systems", LECTURE),
        ("CS-223L", "Database Lab", LAB),
        ("CS-225", "Computer Organization & Assembly Language", LECTURE),
        ("MT-201", "Linear Algebra", LECTURE),
        ("SE-201", "Software Engineering", LECTURE),
        ("MT-206", "Probability & Statistics", LECTURE),
    ],
    6: [
        ("CS-351", "AI Theory", LECTURE),
        ("CS-351L", "AI Lab", LAB),
        ("CS-353", "Design & Analysis of Algorithms", LECTURE),
        ("CS-355", "Information Security", LECTURE),
        ("CS-357", "DevOps", LECTURE),
        ("CS-359", "Mobile App Development", LECTURE),
        ("CS-359L", "Mobile App Dev Lab", LAB),
        ("MG-301", "Technopreneurship", LECTURE),
    ],
    8: [
        ("CS-451", "Machine Learning", LECTURE),
        ("CS-451L", "Machine Learning Lab", LAB),
        ("CS-453", "Cloud Computing", LECTURE),
        ("CS-455", "Parallel & Distributed Computing", LECTURE),
        ("HU-401", "Professional Practices", LECTURE),
        ("CS-457", "Computer Vision", LECTURE),
        ("CS-499", "Final Year Project-II", LECTURE),
        ("CS-459", "Blockchain Fundamentals", LECTURE),
    ],
}

TEACHER_NAMES = [
    "Dr. Usman Tariq", "Ms. Hira Saleem", "Mr. Bilal Ahmed", "Dr. Sana Javed",
    "Mr. Kamran Akhtar", "Ms. Fatima Noor", "Dr. Imran Haider", "Ms. Maryam Iqbal",
    "Mr. Hamza Sheikh", "Dr. Nadia Aslam", "Mr. Faisal Mehmood", "Ms. Zainab Ali",
    "Dr. Asad Butt", "Ms. Rabia Anwar", "Mr. Waqas Yousaf", "Dr. Saima Rehman",
    "Mr. Adeel Qureshi", "Ms. Mehwish Shah", "Dr. Tahir Mahmood", "Ms. Sidra Malik",
    "Mr. Junaid Akram", "Dr. Farah Naz", "Mr. Shahzad Gill", "Ms. Amna Riaz",
    "Dr. Omer Farooq", "Ms. Kiran Abbas", "Mr. Zeeshan Haider", "Ms. Nimra Aziz",
    "Dr. Ali Raza", "Ms. Saba Karim",
]

VISITING_NAMES = ["Mr. Arsalan Mirza (Visiting)", "Ms. Huma Siddiqui (Visiting)",
                  "Dr. Khalid Pervaiz (Visiting)", "Mr. Danish Iqbal (Visiting)"]

# Subjects usually taught by visiting / industry faculty who are on campus only a
# few mornings a week. Their sessions have tiny domains: plain chronological
# backtracking reaches them LAST and thrashes, while MRV schedules them FIRST.
VISITING_SUBJECTS = ["MG-301", "HU-110", "HU-112", "HU-401"]

LECTURE_CAPS = [40, 45, 50, 50, 55, 60, 60, 70, 80, 120]
LAB_CAPS = [50, 60, 45, 50, 40]

# Days on campus for visiting faculty (3 morning periods per day)
VISITING_DAYS = {"small": 3, "medium": 3, "large": 2}

# size -> (sections [(name, semester, students, n_courses)], n_teachers, n_lecture_rooms, n_labs)
SIZES = {
    "small": (
        [("BSCS-6C", 6, 45, 6), ("BSCS-4B", 4, 48, 4)],
        6, 4, 2,
    ),
    "medium": (
        [
            ("BSCS-2A", 2, 50, 7), ("BSCS-2B", 2, 46, 7), ("BSCS-4A", 4, 48, 7),
            ("BSCS-4B", 4, 42, 7), ("BSCS-6A", 6, 44, 6), ("BSCS-6C", 6, 45, 6),
        ],
        14, 6, 3,
    ),
    "large": (
        [
            ("BSCS-2A", 2, 55, 7), ("BSCS-2B", 2, 50, 7), ("BSCS-2C", 2, 46, 7),
            ("BSCS-4A", 4, 52, 7), ("BSCS-4B", 4, 48, 7), ("BSCS-4C", 4, 40, 7),
            ("BSCS-6A", 6, 47, 8), ("BSCS-6B", 6, 43, 7), ("BSCS-6C", 6, 45, 8),
            ("BSCS-8A", 8, 41, 7), ("BSCS-8B", 8, 38, 7),
            ("BSSE-2A", 2, 44, 7), ("BSSE-4A", 4, 42, 7), ("BSSE-6A", 6, 39, 7),
        ],
        28, 10, 5,
    ),
}


def _pick_courses(rng: random.Random, semester: int, n: int) -> list[tuple[str, str, str]]:
    """Keep the semester's labs (at most 2), fill with lectures in catalog order,
    and always keep the semester's visiting-faculty subject (listed last)."""
    items = CATALOG[semester]
    labs = [c for c in items if c[2] == LAB][:2]
    visiting = [c for c in items if c[0] in VISITING_SUBJECTS][:1]
    lectures = [c for c in items if c[2] == LECTURE and c not in visiting]
    n_regular = max(0, n - len(labs) - len(visiting))
    return labs + lectures[:n_regular] + visiting


def _make_visiting(rng: random.Random, i: int, grid: TimeGrid, n_days: int) -> Teacher:
    """Visiting teacher: available only the first 3 periods of `n_days` days."""
    days = sorted(rng.sample(range(grid.n_days), n_days))
    available = {Slot(d, p) for d in days for p in range(3)}
    return Teacher(
        id=f"V{i + 1:02d}",
        name=VISITING_NAMES[i % len(VISITING_NAMES)],
        max_hours_per_day=3,
        unavailable_slots=[s for s in grid.all_slots() if s not in available],
        preferred_slots=sorted(available),
    )


def _make_teachers(rng: random.Random, n: int, grid: TimeGrid) -> list[Teacher]:
    teachers = []
    all_slots = grid.all_slots()
    for i in range(n):
        tid = f"T{i + 1:02d}"
        unavailable: set[Slot] = set(rng.sample(all_slots, rng.randint(2, 6)))
        if rng.random() < 0.2:  # visiting / part-time faculty: two days off campus
            for d in rng.sample(range(grid.n_days), 2):
                unavailable.update(Slot(d, p) for p in range(grid.n_periods))
        preferred: list[Slot] = []
        r = rng.random()
        if r < 0.45:  # prefers mornings
            preferred = [Slot(d, p) for d in range(grid.n_days) for p in range(3)]
        elif r < 0.65:  # prefers afternoons
            preferred = [Slot(d, p) for d in range(grid.n_days) for p in range(2, grid.n_periods - 1)]
        preferred = [s for s in preferred if s not in unavailable]
        teachers.append(
            Teacher(
                id=tid,
                name=TEACHER_NAMES[i % len(TEACHER_NAMES)],
                max_hours_per_day=rng.choice([3, 4, 4]),
                unavailable_slots=sorted(unavailable),
                preferred_slots=preferred,
            )
        )
    return teachers


def generate(size: str = "medium", seed: int = 7) -> Problem:
    """Build one of the sample instances ("small" | "medium" | "large")."""
    rng = random.Random(f"{size}-{seed}")
    grid = TimeGrid()
    section_specs, n_teachers, n_lect, n_labs = SIZES[size]

    teachers = _make_teachers(rng, n_teachers, grid)
    rooms = [Room(f"Room-{101 + i}", f"Room-{101 + i}", LECTURE_CAPS[i], LECTURE) for i in range(n_lect)]
    rooms += [Room(f"Lab-{i + 1}", f"Lab-{i + 1}", LAB_CAPS[i], LAB) for i in range(n_labs)]
    sections = [Section(name.replace("-", ""), name, students) for name, _, students, _ in section_specs]

    # Each subject is owned by 1-2 teachers (so e.g. the same person teaches DAA to 6A and 6C).
    load = {t.id: 0 for t in teachers}
    owners: dict[str, list[str]] = {}
    courses: list[Course] = []
    visiting: dict[str, Teacher] = {}
    for (name, semester, _students, n_courses), section in zip(section_specs, sections):
        for code, title, ctype in _pick_courses(rng, semester, n_courses):
            # Visiting faculty teach at most 2 sections of their subject.
            v = visiting.get(code)
            if code in VISITING_SUBJECTS and (v is None or load[v.id] < 2):
                if v is None:
                    v = visiting[code] = _make_visiting(rng, len(visiting), grid, VISITING_DAYS[size])
                    teachers.append(v)
                    load[v.id] = 0
                load[v.id] += 1
                courses.append(Course(f"{section.id}-{code}", code, title, v.id, section.id, LECTURE, 2, 1))
                continue
            if code not in owners:
                pool = sorted((t for t in teachers if t.id not in {x.id for x in visiting.values()}), key=lambda t: (load[t.id], rng.random()))
                owners[code] = [t.id for t in pool[: rng.choice([1, 2])]]
            # least-loaded owner (ties random); give the subject a new owner if all are busy
            cand = sorted(owners[code], key=lambda tid: (load[tid], rng.random()))
            teacher_id = cand[0]
            if load[teacher_id] >= 4:
                regular = [tid for tid in load if not tid.startswith("V")]
                teacher_id = min(regular, key=lambda tid: (load[tid], rng.random()))
                owners[code].append(teacher_id)
            is_lab = ctype == LAB
            load[teacher_id] += 1
            courses.append(
                Course(
                    id=f"{section.id}-{code}",
                    code=code,
                    title=title,
                    teacher_id=teacher_id,
                    section_id=section.id,
                    type=ctype,
                    sessions_per_week=1 if is_lab else 2,
                    duration_slots=2 if is_lab else 1,
                )
            )

    return Problem(
        name=f"Sample {size} ({len(courses)} courses)",
        grid=grid,
        teachers={t.id: t for t in teachers},
        rooms={r.id: r for r in rooms},
        sections={s.id: s for s in sections},
        courses={c.id: c for c in courses},
    )


def make_impossible() -> Problem:
    """A tiny instance with no solution: one teacher, 7 sessions, only 6 usable slots."""
    grid = TimeGrid(days=["Mon", "Tue"], period_labels=["08:00-09:30", "09:30-11:00", "11:00-12:30"])
    teacher = Teacher("T1", "Dr. Overbooked", 4)
    rooms = {"R1": Room("R1", "Room-101", 50, LECTURE), "R2": Room("R2", "Room-102", 50, LECTURE)}
    sections = {f"S{i}": Section(f"S{i}", f"BSCS-{i}A", 40) for i in range(1, 5)}
    courses = {
        f"C{i}": Course(f"C{i}", f"CS-10{i}", f"Course {i}", "T1", f"S{(i % 4) + 1}", LECTURE, 2 if i < 4 else 1, 1)
        for i in range(1, 5)
    }
    return Problem("Impossible", grid, {"T1": teacher}, rooms, sections, courses)


def write_samples(folder: str | Path = "data") -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for size in SIZES:
        path = folder / f"sample_{size}.json"
        save_json(generate(size), path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write_samples(Path(__file__).resolve().parent.parent / "data"):
        print("wrote", p)
