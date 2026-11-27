from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from solarcheck_agent.perception.hog import HOGTransformer


def build_hog_svm(random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("hog", HOGTransformer()),
            ("scale", StandardScaler()),
            (
                "svm",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=random_state,
                        tol=1e-3,
                    ),
                    method="sigmoid",
                    cv=2,
                ),
            ),
        ]
    )
