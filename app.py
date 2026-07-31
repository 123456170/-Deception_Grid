"""
DeceptionGrid
=============

An offline, simulated deception platform for deploying, managing, and analyzing
decoys, honeytokens, attacker interactions, attack-path reconstruction,
adaptive placement, and simulated policy response.

Deployment:
    streamlit run app.py

This app is intentionally self-contained:
    - No real production network exposure
    - No paid APIs
    - No cloud services
    - No external models required
    - All data is simulated and stored in-memory

Embedded README / deception strategy
------------------------------------
DeceptionGrid treats decoys as tripwires and intelligence collectors. The goal
is not to perfectly emulate production, but to create plausible, low-value-looking
but operationally interesting objects that encourage an intruder to reveal
intent, tooling, and path.

Core deception strategy:
1. Mimic real asset fingerprints:
   Decoys inherit OS, service, subnet, and naming patterns from selected real
   simulated assets.
2. Seed unique honeytokens:
   Every fake credential, API key, document marker, or DSN is unique and
   trackable. Any use is high-confidence because legitimate systems should
   never use these values.
3. Capture interactions:
   Commands, files touched, protocols, and lateral-movement attempts are
   recorded per decoy interaction.
4. Reconstruct attack paths:
   Graph analysis links the touched decoy backward toward likely entry points
   and forward toward likely real targets.
5. Adapt placement:
   Real assets are scored by value, exposure, graph connectivity, incident
   heat, and existing decoy coverage.
6. Trigger simulated policy actions:
   High-confidence honeytoken use can trigger simulated isolation, identity
   disablement, or step-up authentication, with audit logs.

Avoiding decoy fingerprinting by sophisticated attackers:
- Rotate decoy fingerprints alongside real asset changes.
- Avoid perfect decoys: real environments have stale names, odd owners, and
  inconsistent patch levels.
- Do not make decoys too attractive: overly sensitive naming can look bait-like.
- Blend decoy density into normal asset sprawl.
- Use honeytokens in realistic locations, not only in obviously fake shares.
- Ensure decoy response behavior matches the mimicked service class.
- Avoid global canary values that are identical across all decoys.
- Periodically test decoys from an attacker perspective without alerting SOC
  users, to detect obvious tells.

Unit tests:
    Unit tests are embedded and can be run from the "Unit Tests" tab.
"""

import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import random
import uuid
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional

try:
    st.set_page_config(
        page_title="DeceptionGrid",
        page_icon="🛰️",
        layout="wide",
    )
except Exception:
    # Allow import in non-Streamlit contexts, such as embedded tests.
    pass


README_MD = """
### Deception strategy

DeceptionGrid uses layered deception:

- **Decoys** mimic real simulated assets by OS, services, subnet, and naming.
- **Honeytokens** are unique fake credentials, API keys, documents, and DSNs.
- **Interaction capture** records commands, files, protocols, and pivot attempts.
- **Attack-path reconstruction** uses graph analysis to infer entry points and
  likely real targets.
- **Adaptive placement** recommends new decoys based on asset value, exposure,
  graph position, incident heat, and existing coverage.
- **Policy hooks** simulate isolation, identity disablement, and step-up auth.

### Avoiding decoy fingerprinting

- Rotate decoy fingerprints with real asset changes.
- Avoid overly perfect or overly sensitive decoy naming.
- Blend decoys into normal asset sprawl.
- Use realistic service behavior and realistic owner/subnet metadata.
- Avoid identical canary values across all decoys.
- Periodically red-team the deception layer itself.
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Asset:
    asset_id: str
    name: str
    asset_type: str
    tier: int
    crown_jewel: bool
    os: str
    services: List[str]
    owner: str
    subnet: str
    risk_score: float = 0.0
    value_score: float = 0.0
    placement_score: float = 0.0


@dataclass
class Decoy:
    decoy_id: str
    name: str
    decoy_type: str
    mimics_asset_id: Optional[str]
    services: List[str]
    credentials: List[Dict[str, str]]
    api_keys: List[str]
    db_records: List[Dict[str, str]]
    file_shares: List[str]
    subnet: str
    os: str
    created_at: str
    fingerprint: str
    interactions_count: int = 0


@dataclass
class HoneyToken:
    token_id: str
    token_type: str
    value: str
    seeded_location: str
    created_at: str
    used: bool = False
    used_at: Optional[str] = None
    source_identity: Optional[str] = None
    incident_id: Optional[str] = None


@dataclass
class Interaction:
    interaction_id: str
    timestamp: str
    decoy_id: str
    source_host: str
    source_identity: str
    protocol: str
    commands: List[str]
    files_touched: List[str]
    lateral_targets: List[str]
    honeytoken_id: Optional[str]
    ttp: List[str]
    incident_id: Optional[str] = None


@dataclass
class Incident:
    incident_id: str
    first_seen: str
    last_seen: str
    severity: str
    confidence: str
    source_identity: str
    source_host: str
    decoy_ids: List[str] = field(default_factory=list)
    honeytoken_ids: List[str] = field(default_factory=list)
    ttps: List[str] = field(default_factory=list)
    entry_point: Optional[str] = None
    likely_targets: List[str] = field(default_factory=list)
    status: str = "open"


@dataclass
class PolicyAction:
    action_id: str
    timestamp: str
    incident_id: str
    source_identity: str
    source_host: str
    action_type: str
    detail: str


class SimulatedEnvironment:
    """
    A fully offline simulated enterprise environment.

    The graph is directed and represents plausible access paths:
        source node -> target node
    """

    def __init__(self, seed: int = 1337):
        self.rng = random.Random(seed)
        self.assets: List[Asset] = []
        self.decoys: List[Decoy] = []
        self.tokens: List[HoneyToken] = []
        self.interactions: List[Interaction] = []
        self.incidents: List[Incident] = []
        self.policy_actions: List[PolicyAction] = []
        self.graph = nx.DiGraph()
        self._build_baseline()

    def _add_asset(
        self,
        asset_id: str,
        name: str,
        asset_type: str,
        tier: int,
        crown_jewel: bool,
        os_name: str,
        services: List[str],
        owner: str,
        subnet: str,
    ) -> Asset:
        asset = Asset(
            asset_id=asset_id,
            name=name,
            asset_type=asset_type,
            tier=tier,
            crown_jewel=crown_jewel,
            os=os_name,
            services=services,
            owner=owner,
            subnet=subnet,
        )
        self.assets.append(asset)
        self.graph.add_node(
            asset_id,
            node_type="asset",
            asset_type=asset_type,
            name=name,
            crown_jewel=crown_jewel,
        )
        return asset

    def _build_baseline(self) -> None:
        self._add_asset(
            "internet",
            "Internet Edge",
            "internet",
            3,
            False,
            "n/a",
            ["edge"],
            "network",
            "0.0.0.0/0",
        )
        self._add_asset(
            "vpn",
            "VPN Concentrator",
            "vpn",
            2,
            False,
            "Linux",
            ["ssl-vpn"],
            "network",
            "10.0.0.0/24",
        )
        self._add_asset(
            "workstation-finance-01",
            "Finance Workstation 01",
            "workstation",
            2,
            False,
            "Windows 11",
            ["smb", "rdp"],
            "finance",
            "10.10.20.0/24",
        )
        self._add_asset(
            "workstation-hr-02",
            "HR Workstation 02",
            "workstation",
            2,
            False,
            "Windows 11",
            ["smb", "rdp"],
            "hr",
            "10.10.21.0/24",
        )
        self._add_asset(
            "admin-jump",
            "Admin Jump Host",
            "jump",
            1,
            False,
            "Windows Server 2022",
            ["rdp", "winrm"],
            "IT",
            "10.10.10.0/24",
        )
        self._add_asset(
            "dc01",
            "Domain Controller 01",
            "domain_controller",
            0,
            True,
            "Windows Server 2022",
            ["ldap", "kerberos", "dns"],
            "IT",
            "10.10.10.0/24",
        )
        self._add_asset(
            "file01",
            "File Server 01",
            "file_server",
            1,
            False,
            "Windows Server 2022",
            ["smb", "dfs"],
            "IT",
            "10.10.30.0/24",
        )
        self._add_asset(
            "db01",
            "SQL Database 01",
            "database",
            0,
            True,
            "Ubuntu 22.04",
            ["mssql", "ssh"],
            "data",
            "10.10.30.0/24",
        )
        self._add_asset(
            "crm01",
            "CRM Application 01",
            "crm",
            1,
            False,
            "Linux",
            ["https", "api"],
            "sales",
            "10.10.40.0/24",
        )
        self._add_asset(
            "backup01",
            "Backup Server 01",
            "backup",
            1,
            False,
            "Linux",
            ["https", "nfs"],
            "IT",
            "10.10.50.0/24",
        )

        edges = [
            ("internet", "vpn"),
            ("internet", "workstation-finance-01"),
            ("internet", "workstation-hr-02"),
            ("vpn", "admin-jump"),
            ("workstation-finance-01", "file01"),
            ("workstation-finance-01", "crm01"),
            ("workstation-hr-02", "file01"),
            ("admin-jump", "dc01"),
            ("admin-jump", "db01"),
            ("admin-jump", "backup01"),
            ("file01", "db01"),
            ("crm01", "db01"),
            ("backup01", "db01"),
        ]
        for source, target in edges:
            self.graph.add_edge(source, target, kind="access")

    def get_asset(self, asset_id: str) -> Optional[Asset]:
        return next((a for a in self.assets if a.asset_id == asset_id), None)

    def get_decoy(self, decoy_id: str) -> Optional[Decoy]:
        return next((d for d in self.decoys if d.decoy_id == decoy_id), None)

    def get_token(self, token_id: str) -> Optional[HoneyToken]:
        return next((t for t in self.tokens if t.token_id == token_id), None)

    def get_incident(self, incident_id: str) -> Optional[Incident]:
        return next((i for i in self.incidents if i.incident_id == incident_id), None)


class DecoyGenerationEngine:
    """
    Generates realistic fake services, credentials, API keys, database records,
    and file shares, parameterized by density and mimicked real assets.
    """

    def __init__(self, env: SimulatedEnvironment):
        self.env = env

    def _fake_password(self) -> str:
        return "Canary-" + uuid.uuid4().hex[:14] + "!"

    def _fake_api_key(self) -> str:
        return "FAKEKEY-" + uuid.uuid4().hex[:18].upper()

    def _decoy_type_for_asset(self, asset: Asset) -> str:
        mapping = {
            "database": "database",
            "file_server": "file_share",
            "crm": "api_key",
            "domain_controller": "credential",
            "workstation": "credential",
            "vpn": "credential",
            "jump": "credential",
            "backup": "database",
        }
        return mapping.get(
            asset.asset_type,
            self.env.rng.choice(
                ["service", "credential", "api_key", "database", "file_share"]
            ),
        )

    def generate(
        self,
        density: float = 0.3,
        mimic_asset_ids: Optional[List[str]] = None,
    ) -> List[Decoy]:
        if density <= 0 or not self.env.assets:
            return []

        count = max(1, int(round(len(self.env.assets) * density)))
        candidates = self.env.assets
        if mimic_asset_ids:
            filtered = [a for a in self.env.assets if a.asset_id in mimic_asset_ids]
            if filtered:
                candidates = filtered

        created: List[Decoy] = []
        for i in range(count):
            mimic = self.env.rng.choice(candidates)
            decoy_type = self._decoy_type_for_asset(mimic)
            seq = len(self.env.decoys) + i + 1
            decoy_id = f"decoy-{decoy_type}-{uuid.uuid4().hex[:6]}"
            name = f"{mimic.name}-canary-{seq}"

            services = list(mimic.services)
            if decoy_type == "service":
                services.append("Terminal-Service-Sim/1.0")
            if decoy_type == "file_share":
                services.append("SMB-Sim/3.1")

            credentials = [
                {
                    "username": f"svc_{mimic.asset_type}_canary",
                    "password": self._fake_password(),
                    "realm": "CORP.LOCAL",
                }
            ]
            if decoy_type == "credential":
                credentials.append(
                    {
                        "username": "admin-canary",
                        "password": self._fake_password(),
                        "realm": mimic.name,
                    }
                )

            api_keys = (
                [self._fake_api_key()]
                if decoy_type in ["api_key", "service", "database", "file_share"]
                else []
            )

            db_records = (
                [
                    {
                        "table": "customer_pii",
                        "sample": "FAKE-ONLY",
                        "canary": uuid.uuid4().hex[:8],
                    }
                ]
                if decoy_type in ["database", "file_share"]
                else []
            )

            file_shares = (
                [f"\\\\{name}\\finance$", f"\\\\{name}\\hr$"]
                if decoy_type in ["file_share", "database"]
                else []
            )

            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "os": mimic.os,
                        "services": services,
                        "subnet": mimic.subnet,
                        "mimics": mimic.asset_id,
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()[:16]

            decoy = Decoy(
                decoy_id=decoy_id,
                name=name,
                decoy_type=decoy_type,
                mimics_asset_id=mimic.asset_id,
                services=services,
                credentials=credentials,
                api_keys=api_keys,
                db_records=db_records,
                file_shares=file_shares,
                subnet=mimic.subnet,
                os=mimic.os,
                created_at=_now(),
                fingerprint=fingerprint,
            )

            self.env.decoys.append(decoy)
            self.env.graph.add_node(
                decoy_id,
                node_type="decoy",
                asset_type=decoy_type,
                name=name,
                crown_jewel=False,
            )

            # Place the decoy near the mimicked asset in the simulated access graph.
            if self.env.graph.has_node(mimic.asset_id):
                predecessors = list(self.env.graph.predecessors(mimic.asset_id))
                for pred in predecessors:
                    self.env.graph.add_edge(pred, decoy_id, kind="l2_exposure")
                if not predecessors:
                    self.env.graph.add_edge(mimic.asset_id, decoy_id, kind="sibling")

            created.append(decoy)

        return created


class HoneyTokenManager:
    """
    Generates unique trackable fake credentials/API keys/documents, seeds them
    into the simulated environment, and fires a high-confidence alert on use.
    """

    def __init__(self, env: SimulatedEnvironment):
        self.env = env

    def _fake_value(self, token_type: str) -> str:
        if token_type == "aws_key":
            return "AKIAFAKE" + uuid.uuid4().hex[:12].upper()
        if token_type == "azure_token":
            return "eyJ0eXAiOiJKV1QiLCJhbGciOiJub25lIn0." + uuid.uuid4().hex[:24]
        if token_type == "api_key":
            return "sk-fake-" + uuid.uuid4().hex[:20]
        if token_type == "kerberos_password":
            return "CanaryKerb-" + uuid.uuid4().hex[:12]
        if token_type == "document_canary":
            return "DOC-CANARY-" + uuid.uuid4().hex[:10]
        return "DSN-fake-" + uuid.uuid4().hex[:12]

    def generate(
        self,
        count: int = 5,
        seed_locations: Optional[List[str]] = None,
    ) -> List[HoneyToken]:
        default_locations = [
            "\\\\file01\\HR$",
            "\\\\file01\\Finance$",
            "decoy:credential-blob",
            "s3://fake-backups/config.json",
            "C:\\sysvol\\scripts\\canary.ini",
        ]
        locations = seed_locations or default_locations
        created: List[HoneyToken] = []

        for _ in range(count):
            token_type = self.env.rng.choice(
                [
                    "aws_key",
                    "azure_token",
                    "api_key",
                    "kerberos_password",
                    "document_canary",
                    "db_dsn",
                ]
            )
            value = self._fake_value(token_type)
            location = self.env.rng.choice(locations)

            token = HoneyToken(
                token_id="ht_" + uuid.uuid4().hex[:8],
                token_type=token_type,
                value=value,
                seeded_location=location,
                created_at=_now(),
            )

            # Seed token into a decoy if one exists.
            if self.env.decoys:
                decoy = self.env.rng.choice(self.env.decoys)
                if token_type in ["aws_key", "azure_token", "api_key"]:
                    decoy.api_keys.append(value)
                elif token_type == "kerberos_password":
                    decoy.credentials.append(
                        {
                            "username": "canary-admin",
                            "password": value,
                            "realm": "CORP.LOCAL",
                        }
                    )
                elif token_type == "document_canary":
                    decoy.file_shares.append(f"\\\\{decoy.name}\\canary.docx")
                else:
                    decoy.db_records.append(
                        {
                            "table": "canary_tokens",
                            "value": value,
                        }
                    )
                token.seeded_location = f"decoy:{decoy.decoy_id}"

            self.env.tokens.append(token)
            created.append(token)

        return created

    def trigger_use(self, token_id: str, interaction: Interaction) -> Incident:
        token = self.env.get_token(token_id)
        if token is None:
            raise ValueError(f"Unknown honeytoken: {token_id}")

        token.used = True
        token.used_at = interaction.timestamp
        token.source_identity = interaction.source_identity

        incident = None
        if token.incident_id:
            incident = self.env.get_incident(token.incident_id)

        if incident is None:
            incident = Incident(
                incident_id="inc_" + uuid.uuid4().hex[:8],
                first_seen=interaction.timestamp,
                last_seen=interaction.timestamp,
                severity="critical",
                confidence="high",
                source_identity=interaction.source_identity,
                source_host=interaction.source_host,
                decoy_ids=[interaction.decoy_id],
                honeytoken_ids=[token_id],
                ttps=list(interaction.ttp),
                entry_point=None,
                likely_targets=[],
                status="open",
            )
            self.env.incidents.append(incident)
            token.incident_id = incident.incident_id

        return incident


class InteractionCapture:
    """
    Records full session detail for decoy interactions:
    commands executed, files touched, and lateral-movement attempts.
    """

    def __init__(self, env: SimulatedEnvironment):
        self.env = env

    def record(
        self,
        decoy_id: str,
        source_host: str,
        source_identity: str,
        protocol: str = "SMB",
        commands: Optional[List[str]] = None,
        files_touched: Optional[List[str]] = None,
        lateral_targets: Optional[List[str]] = None,
        honeytoken_id: Optional[str] = None,
        ttp: Optional[List[str]] = None,
        timestamp: Optional[str] = None,
    ) -> Interaction:
        decoy = self.env.get_decoy(decoy_id)
        if decoy is None:
            raise ValueError(f"Unknown decoy: {decoy_id}")

        ts = timestamp or _now()
        interaction = Interaction(
            interaction_id="int_" + uuid.uuid4().hex[:8],
            timestamp=ts,
            decoy_id=decoy_id,
            source_host=source_host,
            source_identity=source_identity,
            protocol=protocol,
            commands=commands or [],
            files_touched=files_touched or [],
            lateral_targets=lateral_targets or [],
            honeytoken_id=honeytoken_id,
            ttp=ttp or [],
            incident_id=None,
        )

        self.env.interactions.append(interaction)

        if not self.env.graph.has_node(source_host):
            self.env.graph.add_node(
                source_host,
                node_type="asset",
                asset_type="unknown",
                name=source_host,
                crown_jewel=False,
            )

        self.env.graph.add_edge(source_host, decoy_id, kind="attacker_to_decoy")

        for target in interaction.lateral_targets:
            if not self.env.graph.has_node(target):
                self.env.graph.add_node(
                    target,
                    node_type="asset",
                    asset_type="unknown",
                    name=target,
                    crown_jewel=False,
                )
            self.env.graph.add_edge(decoy_id, target, kind="pivot_attempt")

        decoy.interactions_count += 1
        return interaction


class AttackPathReconstructor:
    """
    Uses graph analysis to link decoy interactions back to likely entry points
    and forward to likely real assets.
    """

    def __init__(self, env: SimulatedEnvironment):
        self.env = env

    def entry_paths(self, node: str, max_paths: int = 3) -> List[str]:
        G = self.env.graph
        if not G.has_node(node):
            return []

        candidates = []
        for n, data in G.nodes(data=True):
            if n == node:
                continue

            is_entry = data.get("asset_type") in ["internet", "vpn"] or (
                G.in_degree(n) == 0 and data.get("node_type") == "asset"
            )
            if not is_entry:
                continue

            try:
                path = nx.shortest_path(G, n, node)
                candidates.append((len(path), path))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

        if not candidates and G.in_degree(node) == 0:
            candidates.append((1, [node]))

        candidates.sort(key=lambda item: item[0])
        return [" -> ".join(path) for _, path in candidates[:max_paths]]

    def likely_targets(self, source_node: str, lateral_targets: List[str]) -> List[str]:
        G = self.env.graph
        targets: List[str] = []
        seen = set()

        for target in lateral_targets:
            if (
                G.has_node(target)
                and G.nodes[target].get("node_type") == "asset"
                and target not in seen
            ):
                seen.add(target)
                targets.append(target)

        try:
            descendants = nx.descendants(G, source_node)
        except nx.NetworkXError:
            descendants = set()

        for n in descendants:
            data = G.nodes.get(n, {})
            if (
                data.get("node_type") == "asset"
                and data.get("asset_type") not in ["internet", "vpn", "unknown"]
                and n not in seen
            ):
                seen.add(n)
                targets.append(n)

        def sort_key(asset_id: str):
            data = G.nodes.get(asset_id, {})
            return (0 if data.get("crown_jewel") else 1, asset_id)

        return sorted(targets, key=sort_key)

    def refresh_incident(self, incident: Incident) -> None:
        interactions = [
            i for i in self.env.interactions if i.incident_id == incident.incident_id
        ]
        if not interactions:
            return

        entry_paths: List[str] = []
        targets: List[str] = []
        ttps: List[str] = []
        decoy_ids = set()
        token_ids = set()
        last_seen = incident.last_seen

        for inter in interactions:
            decoy_ids.add(inter.decoy_id)
            if inter.honeytoken_id:
                token_ids.add(inter.honeytoken_id)

            ttps.extend(inter.ttp)
            entry_paths.extend(self.entry_paths(inter.decoy_id))
            entry_paths.extend(self.entry_paths(inter.source_host))
            targets.extend(self.likely_targets(inter.source_host, inter.lateral_targets))

            if inter.timestamp > last_seen:
                last_seen = inter.timestamp

        if entry_paths:
            incident.entry_point = sorted(set(entry_paths), key=len)[0]
        else:
            incident.entry_point = None

        seen = set()
        unique_targets = []
        for target in targets:
            if target not in seen:
                seen.add(target)
                unique_targets.append(target)

        incident.likely_targets = unique_targets[:10]
        incident.ttps = sorted(set(ttps))
        incident.decoy_ids = sorted(decoy_ids)
        incident.honeytoken_ids = sorted(token_ids)
        incident.last_seen = last_seen


class AdaptivePlacementEngine:
    """
    Scores real simulated assets by risk/value and recommends where new decoys
    should be deployed next.
    """

    def __init__(self, env: SimulatedEnvironment):
        self.env = env

    def score_assets(self) -> List[Asset]:
        coverage = Counter(d.mimics_asset_id for d in self.env.decoys)
        incident_heat = Counter()
        for incident in self.env.incidents:
            for target in incident.likely_targets:
                incident_heat[target] += 1

        scored: List[Asset] = []
        exposure_map = {
            "internet": 35.0,
            "vpn": 30.0,
            "workstation": 25.0,
            "jump": 25.0,
            "domain_controller": 20.0,
            "database": 20.0,
            "file_server": 15.0,
            "crm": 15.0,
            "backup": 15.0,
        }

        for asset in self.env.assets:
            degree = (
                self.env.graph.degree(asset.asset_id)
                if self.env.graph.has_node(asset.asset_id)
                else 0
            )

            value = 100.0 if asset.crown_jewel else max(25.0, 85.0 - asset.tier * 20.0)
            exposure = exposure_map.get(asset.asset_type, 10.0)
            heat = incident_heat.get(asset.asset_id, 0) * 25.0
            coverage_penalty = coverage.get(asset.asset_id, 0) * 18.0

            risk = min(100.0, exposure + degree * 2.0 + heat)
            placement = max(0.0, value * 0.45 + risk * 0.45 + heat - coverage_penalty)

            asset.value_score = round(value, 1)
            asset.risk_score = round(risk, 1)
            asset.placement_score = round(placement, 1)
            scored.append(asset)

        scored.sort(key=lambda a: a.placement_score, reverse=True)
        return scored

    def recommend(self, limit: int = 5) -> List[Dict[str, object]]:
        scored = self.score_assets()
        recommendations = []
        for asset in scored[:limit]:
            reason = "crown jewel" if asset.crown_jewel else "high exposure/value"
            recommendations.append(
                {
                    "asset": asset.asset_id,
                    "score": asset.placement_score,
                    "recommendation": f"Deploy {asset.asset_type} decoy mimicking {asset.name}",
                    "reason": reason,
                }
            )
        return recommendations


class PolicyHooks:
    """
    Simulates isolation, identity disablement, and step-up authentication
    actions, with full audit logging.
    """

    def __init__(self, env: SimulatedEnvironment):
        self.env = env
        self._seen = set()

    def evaluate(self, interaction: Interaction, incident: Incident) -> None:
        if incident is None:
            return

        planned = []
        if incident.confidence == "high" or incident.severity == "critical":
            planned = [
                ("isolate_host", f"Simulated NAC quarantine for {interaction.source_host}"),
                ("disable_identity", f"Simulated AD disable for {interaction.source_identity}"),
                ("step_up_auth", f"Require FIDO2/MFA for {interaction.source_identity}"),
            ]
        elif incident.confidence == "medium" or incident.severity == "medium":
            planned = [
                ("step_up_auth", f"Step-up authentication for {interaction.source_identity}")
            ]

        for action_type, detail in planned:
            key = (
                incident.incident_id,
                interaction.source_host,
                interaction.source_identity,
                action_type,
            )
            if key in self._seen:
                continue

            self._seen.add(key)
            self.env.policy_actions.append(
                PolicyAction(
                    action_id="act_" + uuid.uuid4().hex[:8],
                    timestamp=interaction.timestamp,
                    incident_id=incident.incident_id,
                    source_identity=interaction.source_identity,
                    source_host=interaction.source_host,
                    action_type=action_type,
                    detail=detail,
                )
            )


class DeceptionGrid:
    """
    Orchestrates all DeceptionGrid modules.
    """

    def __init__(self, seed: int = 1337):
        self.env = SimulatedEnvironment(seed=seed)
        self.decoy_engine = DecoyGenerationEngine(self.env)
        self.honeytokens = HoneyTokenManager(self.env)
        self.capture = InteractionCapture(self.env)
        self.reconstructor = AttackPathReconstructor(self.env)
        self.placement = AdaptivePlacementEngine(self.env)
        self.policy = PolicyHooks(self.env)

    def generate_decoys(
        self,
        density: float = 0.3,
        mimic_asset_ids: Optional[List[str]] = None,
    ) -> List[Decoy]:
        return self.decoy_engine.generate(density=density, mimic_asset_ids=mimic_asset_ids)

    def generate_honeytokens(
        self,
        count: int = 5,
        seed_locations: Optional[List[str]] = None,
    ) -> List[HoneyToken]:
        return self.honeytokens.generate(count=count, seed_locations=seed_locations)

    def _create_incident(
        self,
        interaction: Interaction,
        severity: str,
        confidence: str,
    ) -> Incident:
        incident = Incident(
            incident_id="inc_" + uuid.uuid4().hex[:8],
            first_seen=interaction.timestamp,
            last_seen=interaction.timestamp,
            severity=severity,
            confidence=confidence,
            source_identity=interaction.source_identity,
            source_host=interaction.source_host,
            decoy_ids=[interaction.decoy_id],
            honeytoken_ids=[interaction.honeytoken_id]
            if interaction.honeytoken_id
            else [],
            ttps=list(interaction.ttp),
            entry_point=None,
            likely_targets=[],
            status="open",
        )
        self.env.incidents.append(incident)
        return incident

    def record_interaction(
        self,
        decoy_id: str,
        source_host: str,
        source_identity: str,
        protocol: str = "SMB",
        commands: Optional[List[str]] = None,
        files_touched: Optional[List[str]] = None,
        lateral_targets: Optional[List[str]] = None,
        honeytoken_id: Optional[str] = None,
        ttp: Optional[List[str]] = None,
        timestamp: Optional[str] = None,
    ):
        interaction = self.capture.record(
            decoy_id=decoy_id,
            source_host=source_host,
            source_identity=source_identity,
            protocol=protocol,
            commands=commands,
            files_touched=files_touched,
            lateral_targets=lateral_targets,
            honeytoken_id=honeytoken_id,
            ttp=ttp,
            timestamp=timestamp,
        )

        if honeytoken_id:
            incident = self.honeytokens.trigger_use(honeytoken_id, interaction)
        else:
            incident = self._create_incident(
                interaction,
                severity="medium",
                confidence="medium",
            )

        interaction.incident_id = incident.incident_id
        self.reconstructor.refresh_incident(incident)
        self.policy.evaluate(interaction, incident)
        return interaction, incident

    def simulate_attack(self, steps: int = 6):
        if not self.env.decoys:
            self.generate_decoys(density=0.3, mimic_asset_ids=None)
        if not self.env.tokens:
            self.generate_honeytokens(count=5)

        source_hosts = [
            a.asset_id
            for a in self.env.assets
            if a.asset_type in ["workstation", "vpn", "jump", "internet"]
        ]
        identities = [
            "alice@corp.local",
            "bob@corp.local",
            "svc_backup",
            "mallory@corp.local",
        ]
        command_pool = [
            "whoami /all",
            "nltest /dclist:corp.local",
            "cmdkey /list",
            'net group "Domain Admins" /domain',
            "dir \\\\file01\\finance$",
            "reg query HKLM\\System\\CurrentControlSet\\Services",
        ]
        file_pool = [
            "\\\\file01\\Finance\\budget.xlsx",
            "\\\\file01\\HR\\salaries.csv",
            "C:\\Users\\Public\\readme.txt",
            "\\\\file01\\IT\\admin.vbs",
        ]
        ttp_pool = [
            "T1078 Valid Accounts",
            "T1021 Remote Services",
            "T1003 OS Credential Dumping",
            "T1046 Network Service Scanning",
            "T1083 File and Directory Discovery",
            "T1021.002 SMB/Windows Admin Shares",
            "T1550 Use Alternate Authentication Material",
        ]
        crown_assets = [a.asset_id for a in self.env.assets if a.crown_jewel]
        base_time = datetime.now()
        results = []

        for step in range(steps):
            decoy = self.env.rng.choice(self.env.decoys)
            source = self.env.rng.choice(source_hosts)
            identity = self.env.rng.choice(identities)
            lateral = (
                self.env.rng.sample(crown_assets, k=min(2, len(crown_assets)))
                if crown_assets
                else []
            )

            token_id = None
            if self.env.tokens and self.env.rng.random() < 0.55:
                token_id = self.env.rng.choice(self.env.tokens).token_id

            commands = self.env.rng.sample(command_pool, k=2)
            files = self.env.rng.sample(file_pool, k=2)
            ttps = self.env.rng.sample(ttp_pool, k=2)
            ts = (base_time + timedelta(seconds=step * 37)).isoformat(timespec="seconds")

            results.append(
                self.record_interaction(
                    decoy_id=decoy.decoy_id,
                    source_host=source,
                    source_identity=identity,
                    protocol=self.env.rng.choice(["SMB", "RDP", "HTTP", "MSSQL"]),
                    commands=commands,
                    files_touched=files,
                    lateral_targets=lateral,
                    honeytoken_id=token_id,
                    ttp=ttps,
                    timestamp=ts,
                )
            )

        return results


def radial_layout(G: nx.DiGraph) -> Dict[str, tuple]:
    nodes = list(G.nodes())
    if not nodes:
        return {}

    center_nodes = [
        n
        for n in nodes
        if G.nodes[n].get("asset_type") in ["internet", "vpn"]
    ]
    other_nodes = [n for n in nodes if n not in center_nodes]
    pos = {}

    if center_nodes:
        for i, n in enumerate(center_nodes):
            pos[n] = (0.0 + 0.12 * i, 0.0)

        for i, n in enumerate(other_nodes):
            angle = 2 * math.pi * i / max(1, len(other_nodes))
            data = G.nodes[n]
            radius = 1.0
            if data.get("node_type") == "decoy":
                radius = 1.45
            elif data.get("crown_jewel"):
                radius = 0.65
            pos[n] = (radius * math.cos(angle), radius * math.sin(angle))
    else:
        for i, n in enumerate(nodes):
            angle = 2 * math.pi * i / max(1, len(nodes))
            pos[n] = (math.cos(angle), math.sin(angle))

    return pos


def render_graph(grid: DeceptionGrid) -> None:
    G = grid.env.graph
    if len(G.nodes) == 0:
        st.info("No graph data available.")
        return

    pos = radial_layout(G)

    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="#b0b0b0"),
            hoverinfo="none",
        )
    )

    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []

    for node in G.nodes():
        x, y = pos[node]
        data = G.nodes[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(node)

        if data.get("node_type") == "decoy":
            node_color.append("#d62728")
            node_size.append(14)
        else:
            node_color.append("#ff7f0e" if data.get("crown_jewel") else "#1f77b4")
            node_size.append(20 if data.get("crown_jewel") else 12)

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="bottom center",
            marker=dict(
                size=node_size,
                color=node_color,
                line=dict(width=1, color="white"),
            ),
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title="Live decoy map: blue=real asset, orange=crown jewel, red=decoy",
        height=560,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
    )

    st.plotly_chart(fig, use_container_width=True)


def get_grid() -> DeceptionGrid:
    if "grid" not in st.session_state:
        st.session_state.grid = DeceptionGrid(seed=1337)
    return st.session_state.grid


def test_honeytoken_alert_on_use():
    grid = DeceptionGrid(seed=901)
    decoys = grid.generate_decoys(density=0.1, mimic_asset_ids=["file01"])
    tokens = grid.generate_honeytokens(count=1, seed_locations=["\\\\file01\\Finance$"])

    interaction, incident = grid.record_interaction(
        decoy_id=decoys[0].decoy_id,
        source_host="workstation-finance-01",
        source_identity="mallory@corp.local",
        protocol="SMB",
        commands=["whoami /all"],
        files_touched=["\\\\file01\\Finance\\budget.xlsx"],
        lateral_targets=["db01"],
        honeytoken_id=tokens[0].token_id,
        ttp=["T1078 Valid Accounts"],
    )

    assert tokens[0].used is True, "Honeytoken was not marked used."
    assert incident.confidence == "high", "Honeytoken use did not create high-confidence incident."
    assert incident.severity == "critical", "Honeytoken incident severity should be critical."
    assert any(
        action.action_type == "isolate_host" for action in grid.env.policy_actions
    ), "Policy hook did not isolate host."


def test_honeytoken_no_alert_without_use():
    grid = DeceptionGrid(seed=902)
    decoys = grid.generate_decoys(density=0.1, mimic_asset_ids=["file01"])
    tokens = grid.generate_honeytokens(count=1)

    interaction, incident = grid.record_interaction(
        decoy_id=decoys[0].decoy_id,
        source_host="workstation-finance-01",
        source_identity="alice@corp.local",
        protocol="SMB",
        commands=["dir"],
        files_touched=[],
        lateral_targets=[],
        honeytoken_id=None,
        ttp=["T1083 File and Directory Discovery"],
    )

    assert tokens[0].used is False, "Honeytoken should not be marked used."
    assert incident.confidence != "high", "Non-token interaction should not be high-confidence."
    assert not incident.honeytoken_ids, "Non-token incident should not contain honeytoken IDs."


def test_attack_path_reconstruction():
    grid = DeceptionGrid(seed=903)
    decoys = grid.generate_decoys(density=0.1, mimic_asset_ids=["file01"])

    interaction, incident = grid.record_interaction(
        decoy_id=decoys[0].decoy_id,
        source_host="workstation-finance-01",
        source_identity="alice@corp.local",
        protocol="SMB",
        commands=["nltest /dclist:corp.local"],
        files_touched=[],
        lateral_targets=["db01"],
        honeytoken_id=None,
        ttp=["T1021 Remote Services"],
    )

    assert incident.entry_point is not None, "Entry point was not reconstructed."
    assert "internet" in incident.entry_point, (
        f"Expected internet in entry path, got: {incident.entry_point}"
    )
    assert "db01" in incident.likely_targets, "Expected db01 as likely pivot target."


def run_unit_tests():
    tests = [
        ("Honeytoken fires high-confidence alert on use", test_honeytoken_alert_on_use),
        ("No honeytoken alert without use", test_honeytoken_no_alert_without_use),
        ("Attack-path reconstruction links entry and target", test_attack_path_reconstruction),
    ]

    results = []
    for name, fn in tests:
        try:
            fn()
            results.append({"test": name, "status": "PASS", "error": ""})
        except AssertionError as exc:
            results.append({"test": name, "status": "FAIL", "error": str(exc)})
        except Exception as exc:
            results.append({"test": name, "status": "ERROR", "error": str(exc)})

    return results


def main():
    grid = get_grid()

    st.title("🛰️ DeceptionGrid")
    st.caption(
        "Offline simulated deception platform: decoys, honeytokens, interaction capture, "
        "attack-path reconstruction, adaptive placement, and simulated policy response."
    )

    with st.sidebar:
        st.header("Controls")

        if st.button("Reset simulation", use_container_width=True):
            st.session_state.pop("grid", None)
            st.session_state.pop("test_results", None)
            st.rerun()

        density = st.slider("Decoy density", 0.05, 1.0, 0.30, 0.05)
        asset_ids = [a.asset_id for a in grid.env.assets]
        mimic_assets = st.multiselect(
            "Mimic real-asset fingerprints",
            asset_ids,
            default=asset_ids[2:5],
        )

        if st.button("Generate decoys", use_container_width=True):
            created = grid.generate_decoys(
                density=density,
                mimic_asset_ids=mimic_assets or None,
            )
            st.success(f"Generated {len(created)} decoys.")

        token_count = st.slider("Honeytokens to generate", 1, 25, 6)
        if st.button("Generate honeytokens", use_container_width=True):
            tokens = grid.generate_honeytokens(count=token_count)
            st.success(f"Generated {len(tokens)} honeytokens.")

        attack_steps = st.slider("Simulated attack steps", 1, 25, 6)
        if st.button("Simulate attacker", use_container_width=True):
            results = grid.simulate_attack(steps=attack_steps)
            st.success(f"Recorded {len(results)} interactions.")

        st.markdown("---")
        st.caption("Fully offline simulation. No real production network exposure.")

    tabs = st.tabs(
        [
            "Overview",
            "Live Decoy Map",
            "Engagement Timeline",
            "Attacker TTPs",
            "Adaptive Placement",
            "Honeytokens",
            "Policy Audit",
            "Unit Tests",
        ]
    )

    with tabs[0]:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Real assets", len(grid.env.assets))
        c2.metric("Decoys", len(grid.env.decoys))
        c3.metric("Honeytokens", len(grid.env.tokens))
        c4.metric("Interactions", len(grid.env.interactions))
        high_confidence = sum(
            1 for incident in grid.env.incidents if incident.confidence == "high"
        )
        c5.metric("High-confidence incidents", high_confidence)

        with st.expander("Deception strategy and anti-fingerprinting README"):
            st.markdown(README_MD)

        st.subheader("Incidents")
        if grid.env.incidents:
            rows = []
            for incident in grid.env.incidents:
                rows.append(
                    {
                        "incident": incident.incident_id,
                        "confidence": incident.confidence,
                        "severity": incident.severity,
                        "source_identity": incident.source_identity,
                        "source_host": incident.source_host,
                        "entry_point": incident.entry_point,
                        "likely_targets": ", ".join(incident.likely_targets),
                        "status": incident.status,
                        "last_seen": incident.last_seen,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No incidents yet. Generate decoys and simulate an attacker.")

    with tabs[1]:
        st.subheader("Live decoy map")
        render_graph(grid)

        if grid.env.decoys:
            decoy_rows = []
            for decoy in grid.env.decoys:
                decoy_rows.append(
                    {
                        "decoy": decoy.decoy_id,
                        "name": decoy.name,
                        "type": decoy.decoy_type,
                        "mimics": decoy.mimics_asset_id,
                        "subnet": decoy.subnet,
                        "os": decoy.os,
                        "fingerprint": decoy.fingerprint,
                        "interactions": decoy.interactions_count,
                    }
                )
            st.dataframe(pd.DataFrame(decoy_rows), use_container_width=True)

    with tabs[2]:
        st.subheader("Engagement timeline")
        if grid.env.interactions:
            rows = []
            for inter in grid.env.interactions:
                rows.append(
                    {
                        "time": inter.timestamp,
                        "decoy": inter.decoy_id,
                        "source_host": inter.source_host,
                        "identity": inter.source_identity,
                        "protocol": inter.protocol,
                        "incident": inter.incident_id,
                    }
                )
            df = pd.DataFrame(rows)
            df["time"] = pd.to_datetime(df["time"])
            chart_df = df.set_index("time").resample("1min").size()
            st.line_chart(chart_df)
            st.dataframe(df.sort_values("time", ascending=False), use_container_width=True)
        else:
            st.info("No interactions recorded yet.")

    with tabs[3]:
        st.subheader("Attacker TTP summary per incident")
        if grid.env.incidents:
            rows = []
            for incident in grid.env.incidents:
                rows.append(
                    {
                        "incident": incident.incident_id,
                        "confidence": incident.confidence,
                        "ttps": ", ".join(incident.ttps),
                        "entry_point": incident.entry_point,
                        "likely_targets": ", ".join(incident.likely_targets),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            ttp_counts = Counter()
            for incident in grid.env.incidents:
                ttp_counts.update(incident.ttps)

            if ttp_counts:
                ttp_df = pd.DataFrame(
                    ttp_counts.items(),
                    columns=["TTP", "count"],
                ).set_index("TTP")
                st.bar_chart(ttp_df)
        else:
            st.info("No incidents available for TTP analysis.")

    with tabs[4]:
        st.subheader("Adaptive decoy placement")
        scored_assets = grid.placement.score_assets()
        score_rows = []
        for asset in scored_assets:
            score_rows.append(
                {
                    "asset": asset.asset_id,
                    "type": asset.asset_type,
                    "crown_jewel": asset.crown_jewel,
                    "value_score": asset.value_score,
                    "risk_score": asset.risk_score,
                    "placement_score": asset.placement_score,
                }
            )
        st.dataframe(pd.DataFrame(score_rows), use_container_width=True)

        recommendations = grid.placement.recommend(limit=5)
        st.markdown("### Recommended next decoy placements")
        st.dataframe(pd.DataFrame(recommendations))

        if st.button("Auto-deploy recommended decoys"):
            target_assets = [r["asset"] for r in recommendations]
            density = max(0.1, len(target_assets) / max(1, len(grid.env.assets)))
            created = grid.generate_decoys(
                density=density,
                mimic_asset_ids=target_assets,
            )
            st.success(f"Deployed {len(created)} recommended decoys.")

    with tabs[5]:
        st.subheader("Honeytokens")
        if grid.env.tokens:
            rows = []
            for token in grid.env.tokens:
                rows.append(
                    {
                        "id": token.token_id,
                        "type": token.token_type,
                        "value": token.value,
                        "seeded_location": token.seeded_location,
                        "used": token.used,
                        "used_at": token.used_at,
                        "incident": token.incident_id,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No honeytokens generated yet.")

    with tabs[6]:
        st.subheader("Policy action audit log")
        if grid.env.policy_actions:
            rows = []
            for action in grid.env.policy_actions:
                rows.append(
                    {
                        "time": action.timestamp,
                        "incident": action.incident_id,
                        "identity": action.source_identity,
                        "host": action.source_host,
                        "action": action.action_type,
                        "detail": action.detail,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No policy actions recorded yet.")

    with tabs[7]:
        st.subheader("Embedded unit tests")
        st.write(
            "These tests validate honeytoken alerting logic and attack-path reconstruction."
        )

        if st.button("Run unit tests"):
            st.session_state.test_results = run_unit_tests()

        if "test_results" in st.session_state:
            test_df = pd.DataFrame(st.session_state.test_results)
            st.dataframe(test_df, use_container_width=True)
            if not test_df.empty and all(test_df["status"] == "PASS"):
                st.success("All unit tests passed.")
            else:
                st.error("One or more unit tests failed.")


if __name__ == "__main__":
    main()