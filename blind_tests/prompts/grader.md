Grade a video quiz. File: grade5_in.json. Each item has a question, the correct
answer ("key"), what counts as right ("accept", incl. time tolerance), and five answers labelled "1"-"5".
Mark each answer 1 (right), 0.5 (partly right: e.g. one of two parts, or just outside tolerance) or 0 (wrong/guess that misses).
Judge only against key + accept; be strict and consistent. Do not open any other file.
Write grade5_out.json = [{"id": "...", "marks": {"1": a, "2": b, "3": c, "4": d, "5": e}}, ...] for every item.
Reply only with the number of items graded.
