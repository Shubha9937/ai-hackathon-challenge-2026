"""Versioned Release Process, Eval Gate CI, Canary/Shadow & One-Step Rollback (Challenge 15)."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from challenges.ch13_evals.runner import EvalSuiteConfig, EvalSuiteRunner, PromptVariant

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_RELEASES_DIR = BASE_DIR / "prod_store" / "releases"


@dataclass
class ReleaseConfig:
    version: str
    prompt_variant: PromptVariant = "standard"
    canary_pct: int = 100
    shadow_enabled: bool = False
    shadow_sample_rate: float = 1.0
    system_prompt_prefix: str = "You are Meridian Supply Co.'s Desk production assistant."
    created_at: str = ""


class ReleaseManager:
    """Manages versioned prompt/config bundles with eval CI gating and 1-step rollback."""

    def __init__(self, releases_dir: Optional[Path] = None, shared_store: Optional[Any] = None):
        env_rel = os.getenv("DESK_RELEASES_DIR", "").strip()
        if releases_dir is not None:
            resolved_dir = Path(releases_dir)
        elif env_rel:
            resolved_dir = Path(env_rel)
        else:
            shared_dir = os.getenv("DESK_SHARED_DATA_DIR", "").strip()
            resolved_dir = (Path(shared_dir) / "releases") if shared_dir else DEFAULT_RELEASES_DIR
        self.releases_dir = resolved_dir
        self.releases_dir.mkdir(parents=True, exist_ok=True)
        self.shared_store = shared_store
        self.active_file = self.releases_dir / "active_release.json"
        self.shadow_file = self.releases_dir / "shadow_release.json"
        self.history_file = self.releases_dir / "history.json"
        self._ensure_default_release()

    def _ensure_default_release(self) -> None:
        init_cfg = {
            "version": "v1.0.0",
            "prompt_variant": "standard",
            "canary_pct": 100,
            "shadow_enabled": False,
            "system_prompt_prefix": "You are Meridian Supply Co.'s Desk production assistant.",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if self.shared_store is not None and hasattr(self.shared_store, "get_active_release_record"):
            if self.shared_store.get_active_release_record() is None:
                self.shared_store.save_release(init_cfg, make_active=True)
            return
        if not self.active_file.exists():
            (self.releases_dir / "v1.0.0.json").write_text(json.dumps(init_cfg, indent=2), encoding="utf-8")
            self.active_file.write_text(json.dumps(init_cfg, indent=2), encoding="utf-8")
            self.history_file.write_text(json.dumps([init_cfg], indent=2), encoding="utf-8")

    def get_active_release(self) -> ReleaseConfig:
        if self.shared_store is not None and hasattr(self.shared_store, "get_active_release_record"):
            rec = self.shared_store.get_active_release_record()
            if rec:
                return ReleaseConfig(**rec)
        data = json.loads(self.active_file.read_text(encoding="utf-8"))
        return ReleaseConfig(**data)

    def get_history(self) -> List[Dict[str, Any]]:
        if self.shared_store is not None and hasattr(self.shared_store, "get_release_history"):
            return self.shared_store.get_release_history()
        if not self.history_file.exists():
            return []
        return json.loads(self.history_file.read_text(encoding="utf-8"))

    def set_shadow_release(self, cfg: Optional[ReleaseConfig]) -> None:
        if cfg is None:
            if self.shared_store is not None and hasattr(self.shared_store, "kv_delete"):
                self.shared_store.kv_delete("desk:shadow_release")
            if self.shadow_file.exists():
                self.shadow_file.unlink()
            return
        payload = {
            "version": cfg.version,
            "prompt_variant": cfg.prompt_variant,
            "canary_pct": cfg.canary_pct,
            "shadow_enabled": True,
            "shadow_sample_rate": cfg.shadow_sample_rate,
            "system_prompt_prefix": cfg.system_prompt_prefix,
            "created_at": cfg.created_at or datetime.now(timezone.utc).isoformat(),
        }
        if self.shared_store is not None and hasattr(self.shared_store, "kv_set"):
            self.shared_store.kv_set("desk:shadow_release", json.dumps(payload, ensure_ascii=False))
        else:
            self.shadow_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_shadow_release(self) -> Optional[ReleaseConfig]:
        if self.shared_store is not None and hasattr(self.shared_store, "kv_get"):
            raw = self.shared_store.kv_get("desk:shadow_release")
            if raw:
                return ReleaseConfig(**json.loads(raw))
        if self.shadow_file.exists():
            return ReleaseConfig(**json.loads(self.shadow_file.read_text(encoding="utf-8")))
        active = self.get_active_release()
        if active.shadow_enabled:
            return ReleaseConfig(
                version=f"{active.version}-shadow",
                prompt_variant=active.prompt_variant,
                canary_pct=0,
                shadow_enabled=True,
                shadow_sample_rate=active.shadow_sample_rate,
                system_prompt_prefix=f"You are Meridian Supply Co.'s Desk shadow candidate ({active.version}).",
                created_at=active.created_at,
            )
        return None

    def select_effective_version(self, request_key: str) -> ReleaseConfig:
        """Select active release or canary split deterministically for incoming request."""
        active = self.get_active_release()
        if active.canary_pct >= 100:
            return active
        bucket = int.from_bytes(request_key.encode("utf-8")[:4].ljust(4, b"0"), "big") % 100
        if bucket < active.canary_pct:
            return active
        hist = self.get_history()
        if len(hist) >= 2:
            return ReleaseConfig(**hist[-2])
        return active

    def deploy(
        self,
        version: str,
        prompt_variant: PromptVariant = "standard",
        canary_pct: int = 100,
        shadow_enabled: bool = False,
        min_pass_rate: float = 0.90,
        min_pass_all_k: float = 0.85,
        eval_trials: int = 1,
        max_eval_tasks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Gate a release behind Challenge 13 Eval CI before promoting to active."""
        cfg = EvalSuiteConfig(
            run_id=f"deploy_gate_{version}",
            trials_per_task=eval_trials,
            min_pass_rate=min_pass_rate,
            min_pass_all_k_rate=min_pass_all_k,
            prompt_variant=prompt_variant,
            max_tasks=max_eval_tasks,
            traces_dir=self.releases_dir / "eval_traces",
            reports_dir=self.releases_dir / "eval_reports",
        )
        scorecard = EvalSuiteRunner(cfg).run_suite()

        if not scorecard.ci_passed:
            return {
                "deployed": False,
                "blocked_by_eval_gate": True,
                "attempted_version": version,
                "active_version_kept": self.get_active_release().version,
                "pass_rate": scorecard.overall_pass_rate,
                "threshold": min_pass_rate,
                "message": (
                    f"Deploy blocked by Eval CI Gate: pass_rate={scorecard.overall_pass_rate:.1%} "
                    f"< {min_pass_rate:.0%}."
                ),
            }

        rel_data = {
            "version": version,
            "prompt_variant": prompt_variant,
            "canary_pct": canary_pct,
            "shadow_enabled": shadow_enabled,
            "shadow_sample_rate": 1.0,
            "system_prompt_prefix": f"You are Meridian Supply Co.'s Desk assistant ({version}).",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if shadow_enabled and canary_pct == 0:
            # Pure shadow mode: candidate executes silently while active_release stays 100% primary
            self.set_shadow_release(ReleaseConfig(**rel_data))
            return {
                "deployed": True,
                "shadow_only": True,
                "blocked_by_eval_gate": False,
                "active_version": self.get_active_release().version,
                "shadow_version": version,
                "canary_pct": 0,
                "shadow_enabled": True,
                "eval_pass_rate": scorecard.overall_pass_rate,
            }

        if self.shared_store is not None and hasattr(self.shared_store, "save_release"):
            self.shared_store.save_release(rel_data, make_active=True)
        else:
            (self.releases_dir / f"{version}.json").write_text(json.dumps(rel_data, indent=2), encoding="utf-8")
            self.active_file.write_text(json.dumps(rel_data, indent=2), encoding="utf-8")

            hist = self.get_history()
            hist.append(rel_data)
            self.history_file.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        if shadow_enabled:
            self.set_shadow_release(ReleaseConfig(**rel_data))
        else:
            self.set_shadow_release(None)

        return {
            "deployed": True,
            "blocked_by_eval_gate": False,
            "active_version": version,
            "canary_pct": canary_pct,
            "shadow_enabled": shadow_enabled,
            "eval_pass_rate": scorecard.overall_pass_rate,
        }

    def rollback(self) -> Dict[str, Any]:
        """One-step instant rollback to the previous verified release."""
        self.set_shadow_release(None)
        if self.shared_store is not None and hasattr(self.shared_store, "rollback_release_record"):
            return self.shared_store.rollback_release_record()
        if self.shared_store is not None and hasattr(self.shared_store, "rollback_release_record"):
            return self.shared_store.rollback_release_record()
        hist = self.get_history()
        if len(hist) < 2:
            active = self.get_active_release()
            return {"rolled_back": False, "active_version": active.version, "message": "No previous release in history."}

        rolled_from = hist.pop()
        target = hist[-1]
        self.active_file.write_text(json.dumps(target, indent=2), encoding="utf-8")
        self.history_file.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        return {
            "rolled_back": True,
            "from_version": rolled_from["version"],
            "active_version": target["version"],
        }
