"""
Generate longer Multi-turn Fact Tracking dataset that stresses context window.

Key differences from generate_dataset.py:
- 30-50 turns per trajectory (vs 10-16)
- Longer filler responses (multiple sentences)
- More facts per trajectory (10-15)
- Probes facts from much earlier in conversation
- Designed to trigger compaction at 1700-2000 tokens
"""

import json
import random
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Literal, Tuple
from pathlib import Path

# Extended vocabularies
PROJECT_NAMES = [
    "Quillwind", "Starforge", "Nimbus", "Vortex", "Cascade",
    "Helix", "Prism", "Vertex", "Nexus", "Quantum",
    "Aurora", "Zenith", "Eclipse", "Horizon", "Catalyst",
    "Tempest", "Obsidian", "Nebula", "Phoenix", "Titan",
]

REGIONS = [
    "us-east-1", "us-east-2", "us-west-1", "us-west-2",
    "eu-west-1", "eu-west-2", "eu-central-1", "eu-north-1",
    "ap-southeast-1", "ap-southeast-2", "ap-northeast-1", "ap-northeast-2",
    "sa-east-1", "ca-central-1", "me-south-1", "af-south-1",
]

DATABASES = [
    "PostgreSQL 16.2", "PostgreSQL 15.4", "MySQL 8.0.35", "MongoDB 7.0",
    "Redis 7.2", "DynamoDB", "Cassandra 4.1", "CockroachDB 23.2",
    "TimescaleDB 2.13", "ClickHouse 24.1", "Elasticsearch 8.12", "Neo4j 5.15",
]

PERSON_NAMES = [
    "Maria Chen", "James Wilson", "Elena Rodriguez", "Alex Kim",
    "Sarah Johnson", "Michael Brown", "Lisa Wang", "David Lee",
    "Emma Thompson", "Robert Garcia", "Jennifer Martinez", "Chris Taylor",
    "Priya Patel", "Daniel Schmidt", "Yuki Tanaka", "Omar Hassan",
    "Isabella Silva", "Nathan O'Brien", "Wei Zhang", "Fatima Al-Rashid",
]

FRAMEWORKS = [
    "FastAPI 0.109", "Django 5.0", "Flask 3.0", "Express 4.18",
    "Spring Boot 3.2", "Rails 7.1", "Next.js 14", "NestJS 10",
    "Phoenix 1.7", "ASP.NET 8", "Gin 1.9", "Echo 4.11",
]

VERSIONS = ["1.0.0", "1.5.2", "2.0.0", "2.1.3", "3.0.0", "3.5.1", "4.0.0", "4.2.1"]

UPTIME_TARGETS = ["99.9%", "99.95%", "99.99%", "99.5%", "99.999%"]

CONNECTION_LIMITS = ["5,000", "10,000", "25,000", "50,000", "100,000", "250,000"]

CACHE_SIZES = ["256MB", "512MB", "1GB", "2GB", "4GB", "8GB", "16GB"]

QUEUE_SYSTEMS = ["RabbitMQ 3.12", "Kafka 3.6", "Redis Streams", "Amazon SQS", "NATS 2.10"]

DEPLOYMENT_TYPES = ["Kubernetes 1.29", "Docker Swarm", "ECS Fargate", "Lambda", "Cloud Run"]

MONITORING_TOOLS = ["Datadog", "Prometheus + Grafana", "New Relic", "Splunk", "CloudWatch"]

BUDGETS = ["$5,000/month", "$10,000/month", "$25,000/month", "$50,000/month", "$100,000/month"]

TEAM_SIZES = ["3 engineers", "5 engineers", "8 engineers", "12 engineers", "20 engineers"]

SPRINT_LENGTHS = ["1 week", "2 weeks", "3 weeks", "4 weeks"]

LAUNCH_DATES = ["Q2 2026", "Q3 2026", "Q4 2026", "Q1 2027", "Q2 2027"]

# Extended filler topics with longer responses
FILLER_CONVERSATIONS = [
    (
        "What are the tradeoffs between SQL and NoSQL databases?",
        "The choice between SQL and NoSQL depends on your data model and access patterns. SQL databases like PostgreSQL offer ACID compliance, complex queries, and mature tooling. NoSQL options like MongoDB provide flexibility with schema evolution and horizontal scaling. For most applications, I'd recommend starting with PostgreSQL unless you have specific requirements for document storage or extreme write throughput."
    ),
    (
        "How should we approach error handling in distributed systems?",
        "Error handling in distributed systems requires thinking about partial failures. Key strategies include circuit breakers to prevent cascade failures, retry with exponential backoff for transient errors, and idempotency keys for safe retries. You should also implement structured logging with correlation IDs to trace requests across services. Consider using a dead letter queue for messages that fail processing repeatedly."
    ),
    (
        "What's a good strategy for API versioning?",
        "API versioning strategies include URL path versioning like /v1/users, header-based versioning, and query parameter versioning. Path versioning is most visible but requires client updates. I recommend header versioning with a default fallback for backward compatibility. The key is establishing a deprecation policy early and communicating changes clearly to consumers through changelogs and sunset headers."
    ),
    (
        "Can you explain the CAP theorem and its implications?",
        "The CAP theorem states that distributed systems can only guarantee two of three properties: Consistency, Availability, and Partition tolerance. Since network partitions are inevitable, the real choice is between CP and AP systems. PostgreSQL with synchronous replication is CP, prioritizing consistency. Cassandra is AP, prioritizing availability. Most modern systems use tunable consistency, allowing per-operation tradeoffs."
    ),
    (
        "What are best practices for logging in production systems?",
        "Production logging should be structured using JSON format for easy parsing. Include correlation IDs, timestamps, service names, and log levels. Log at request boundaries with timing information. Avoid logging sensitive data like passwords or PII. Use log aggregation with tools like the ELK stack or Datadog. Set up alerts on error rates and latency percentiles rather than individual errors."
    ),
    (
        "How do microservices communicate effectively?",
        "Microservices communication patterns include synchronous REST or gRPC calls and asynchronous messaging via queues or event streams. REST is simpler but creates coupling. Event-driven architecture with Kafka or RabbitMQ enables loose coupling and better resilience. Consider the choreography vs orchestration tradeoff. Service meshes like Istio can handle cross-cutting concerns like retries and circuit breaking."
    ),
    (
        "What's the difference between horizontal and vertical scaling?",
        "Vertical scaling means adding more CPU, memory, or disk to existing machines. It's simpler but has limits and creates single points of failure. Horizontal scaling adds more machines, distributing load across them. It requires stateless application design and proper load balancing. Most cloud-native applications use horizontal scaling with auto-scaling groups based on CPU or request metrics."
    ),
    (
        "Should we use containers or VMs for deployment?",
        "Containers offer faster startup, smaller footprint, and better resource utilization than VMs. They're ideal for microservices and CI/CD pipelines. However, VMs provide stronger isolation, which matters for multi-tenant environments or strict compliance requirements. Many organizations use both: containers on VMs, with the VM providing the security boundary. Kubernetes has become the standard container orchestration platform."
    ),
    (
        "What's a good approach to database migrations?",
        "Database migrations should be version-controlled and automated. Use tools like Flyway or Alembic to track schema versions. Always make migrations backward-compatible to enable zero-downtime deployments. Add new columns as nullable first, then backfill data, then add constraints. For large tables, consider online migration tools like gh-ost to avoid locking. Test migrations in staging with production-like data volumes."
    ),
    (
        "How can we implement feature flags effectively?",
        "Feature flags enable gradual rollouts, A/B testing, and kill switches. Use a dedicated service like LaunchDarkly or open-source Unleash. Categorize flags: release flags for gradual rollouts, experiment flags for A/B tests, and ops flags for operational control. Clean up temporary flags after full rollout to avoid technical debt. Target flags by user segments, percentage rollouts, or specific user IDs for beta testing."
    ),
    (
        "What are the benefits of infrastructure as code?",
        "Infrastructure as Code with tools like Terraform or Pulumi provides version control for infrastructure, reproducible environments, and peer review for changes. It enables disaster recovery by quickly recreating infrastructure. IaC reduces configuration drift between environments. Use modules for reusability and state locking to prevent concurrent modifications. Integrate with CI/CD for automated infrastructure updates."
    ),
    (
        "How should we handle secrets management?",
        "Never store secrets in code or environment files committed to version control. Use a dedicated secrets manager like HashiCorp Vault, AWS Secrets Manager, or Kubernetes secrets with encryption. Rotate secrets regularly and automatically. Implement least-privilege access with audit logging. For development, use tools like direnv with local secret files in gitignore. Consider using short-lived credentials where possible."
    ),
    (
        "What's the best way to monitor application performance?",
        "Application monitoring should cover the four golden signals: latency, traffic, errors, and saturation. Use distributed tracing with OpenTelemetry to understand request flows. Set up dashboards for key business metrics alongside technical ones. Define SLOs and create alerts based on error budgets rather than individual thresholds. Include synthetic monitoring to catch issues before users report them."
    ),
    (
        "Can you explain blue-green deployments?",
        "Blue-green deployment maintains two identical production environments. The live environment serves traffic while updates go to the idle one. After testing, you switch traffic instantly via load balancer or DNS. This enables zero-downtime deployments and instant rollback. The downside is requiring double the infrastructure during deployment. For databases, use backward-compatible migrations to support both versions during transition."
    ),
    (
        "What are circuit breakers in microservices?",
        "Circuit breakers prevent cascade failures by detecting when a downstream service is unhealthy. When failure rate exceeds a threshold, the circuit opens and fails fast instead of waiting for timeouts. After a cooldown period, it enters half-open state to test if the service recovered. Libraries like Resilience4j or Hystrix implement this pattern. Combine with retry logic and fallback responses for resilient systems."
    ),
    (
        "How do we handle database connection pooling?",
        "Connection pooling reuses database connections to avoid the overhead of establishing new ones. Configure pool size based on expected concurrent requests and database limits. Use tools like PgBouncer for PostgreSQL or ProxySQL for MySQL to pool across application instances. Monitor active vs idle connections. Set appropriate timeouts to reclaim stale connections. Consider connection pool per replica for read scaling."
    ),
    (
        "What's the best approach to API rate limiting?",
        "Rate limiting protects services from abuse and ensures fair resource allocation. Implement at multiple levels: API gateway for external limits, service-level for internal limits. Use token bucket or sliding window algorithms. Return 429 status with Retry-After header. Store rate limit state in Redis for distributed systems. Consider different limits for authenticated vs anonymous users and different tiers."
    ),
    (
        "How should we structure our CI/CD pipeline?",
        "A good CI/CD pipeline includes linting, unit tests, integration tests, security scanning, and deployment stages. Use caching to speed up builds. Run tests in parallel when possible. Gate deployments on test success and security checks. Implement progressive rollouts to production. Include automatic rollback on failure detection. Keep pipeline configuration in the repository alongside code for version control."
    ),
]


@dataclass
class Fact:
    """A single fact that can be probed."""
    category: str
    key: str
    value: str
    turn_injected: int


@dataclass
class Turn:
    """A single turn in the conversation."""
    turn_idx: int
    turn_type: Literal["fact_injection", "filler", "probe"]
    user_text: str
    assistant_text: str = ""  # Pre-generated for filler turns
    probe_fact_category: str = ""
    probe_expected_answer: str = ""
    facts_introduced: List[Dict] = None


@dataclass
class Trajectory:
    """A complete conversation trajectory."""
    trajectory_id: int
    num_turns: int
    turns: List[Turn]
    all_facts: List[Fact]
    estimated_tokens: int = 0  # Rough estimate


def estimate_tokens(text: str) -> int:
    """Rough token estimate (4 chars per token)."""
    return len(text) // 4


def generate_fact(category: str, existing_facts: List[Fact], turn_idx: int) -> Tuple[Fact, str]:
    """Generate a single fact of the given category."""
    fact_generators = {
        "project": (PROJECT_NAMES, "project name", "I'm working on a project called {}"),
        "region": (REGIONS, "deployment region", "The deployment region is {}"),
        "database": (DATABASES, "database", "We're using {} as the primary database"),
        "lead": (PERSON_NAMES, "team lead", "The team lead is {}"),
        "framework": (FRAMEWORKS, "API framework", "The API is built with {}"),
        "uptime": (UPTIME_TARGETS, "uptime target", "We're targeting {} uptime"),
        "connections": (CONNECTION_LIMITS, "connection limit", "We need to handle {} concurrent connections"),
        "version": (VERSIONS, "API version", "We're on API version {}"),
        "cache": (CACHE_SIZES, "cache size", "The Redis cache is configured for {}"),
        "queue": (QUEUE_SYSTEMS, "message queue", "We're using {} for async processing"),
        "deployment": (DEPLOYMENT_TYPES, "deployment platform", "We're deploying to {}"),
        "monitoring": (MONITORING_TOOLS, "monitoring tool", "We're using {} for monitoring"),
        "budget": (BUDGETS, "infrastructure budget", "The monthly infrastructure budget is {}"),
        "team_size": (TEAM_SIZES, "team size", "The team currently has {}"),
        "sprint": (SPRINT_LENGTHS, "sprint length", "We're doing {} sprints"),
        "launch": (LAUNCH_DATES, "launch target", "We're targeting launch in {}"),
    }

    if category not in fact_generators:
        raise ValueError(f"Unknown category: {category}")

    values, key, template = fact_generators[category]
    value = random.choice(values)
    fact = Fact(category, key, value, turn_idx)
    text = template.format(value)
    return fact, text


def generate_fact_injection_turn(turn_idx: int, existing_facts: List[Fact]) -> Tuple[Turn, List[Fact]]:
    """Generate a turn that introduces 1-3 new facts."""
    all_categories = [
        "project", "region", "database", "lead", "framework", "uptime",
        "connections", "version", "cache", "queue", "deployment", "monitoring",
        "budget", "team_size", "sprint", "launch"
    ]

    existing_categories = {f.category for f in existing_facts}
    available = [c for c in all_categories if c not in existing_categories]

    if not available:
        # All facts assigned, can't inject more
        return generate_filler_turn(turn_idx), []

    num_facts = min(random.randint(1, 3), len(available))
    chosen = random.sample(available, num_facts)

    new_facts = []
    text_parts = []

    for category in chosen:
        fact, text = generate_fact(category, existing_facts, turn_idx)
        new_facts.append(fact)
        text_parts.append(text)

    user_text = ". ".join(text_parts) + "."

    return Turn(
        turn_idx=turn_idx,
        turn_type="fact_injection",
        user_text=user_text,
        facts_introduced=[asdict(f) for f in new_facts],
    ), new_facts


def generate_filler_turn(turn_idx: int) -> Turn:
    """Generate a filler turn with substantial conversation."""
    question, response = random.choice(FILLER_CONVERSATIONS)
    return Turn(
        turn_idx=turn_idx,
        turn_type="filler",
        user_text=question,
        assistant_text=response,
    )


def generate_probe_turn(turn_idx: int, facts: List[Fact], min_distance: int = 5) -> Turn:
    """Generate a probe for a fact from earlier in conversation."""
    eligible = [f for f in facts if turn_idx - f.turn_injected >= min_distance]

    if not eligible:
        eligible = facts[:len(facts)//2] if len(facts) > 1 else facts

    if not eligible:
        return generate_filler_turn(turn_idx)

    # Prefer older facts (harder to remember)
    fact = random.choice(eligible)

    probe_templates = {
        "project": ["What's the project name again?", "Remind me what project we're working on?"],
        "region": ["Which deployment region did we choose?", "What region are we deploying to?"],
        "database": ["What database are we using?", "Which database did we decide on?"],
        "lead": ["Who's the team lead?", "What's the team lead's name again?"],
        "framework": ["What framework is the API using?", "Which framework did we pick?"],
        "uptime": ["What uptime target are we aiming for?", "What's our availability goal?"],
        "connections": ["How many concurrent connections do we need to support?", "What's our connection limit?"],
        "version": ["What API version are we on?", "Which version number did we mention?"],
        "cache": ["What's the cache size we configured?", "How much Redis cache did we allocate?"],
        "queue": ["What message queue are we using?", "Which queue system did we choose?"],
        "deployment": ["What platform are we deploying to?", "Which deployment platform did we pick?"],
        "monitoring": ["What monitoring tool are we using?", "Which monitoring system did we choose?"],
        "budget": ["What's our monthly infrastructure budget?", "How much is the infrastructure budget?"],
        "team_size": ["How many engineers are on the team?", "What's the current team size?"],
        "sprint": ["How long are our sprints?", "What sprint length are we using?"],
        "launch": ["When are we targeting launch?", "What's our launch target date?"],
    }

    templates = probe_templates.get(fact.category, ["What was the {} I mentioned?"])
    question = random.choice(templates)

    return Turn(
        turn_idx=turn_idx,
        turn_type="probe",
        user_text=question,
        probe_fact_category=fact.category,
        probe_expected_answer=fact.value,
    )


def generate_trajectory(trajectory_id: int, min_turns: int = 30, max_turns: int = 50) -> Trajectory:
    """Generate a longer trajectory designed to stress context window."""
    num_turns = random.randint(min_turns, max_turns)

    turns = []
    all_facts = []
    total_tokens = 0

    # Phase 1: Establish facts (first 10-15 turns)
    fact_injection_turns = random.randint(8, 12)

    for turn_idx in range(num_turns):
        if turn_idx < fact_injection_turns:
            # Early phase: mix of facts and filler
            if random.random() < 0.6 or len(all_facts) < 4:
                turn, new_facts = generate_fact_injection_turn(turn_idx, all_facts)
                all_facts.extend(new_facts)
            else:
                turn = generate_filler_turn(turn_idx)
        elif turn_idx < num_turns - 5:
            # Middle phase: mostly filler with occasional probes
            r = random.random()
            if r < 0.15 and len(all_facts) < 14:
                # Occasional new fact
                turn, new_facts = generate_fact_injection_turn(turn_idx, all_facts)
                all_facts.extend(new_facts)
            elif r < 0.40:
                # Probe earlier facts
                turn = generate_probe_turn(turn_idx, all_facts, min_distance=8)
            else:
                # Filler conversation
                turn = generate_filler_turn(turn_idx)
        else:
            # Final phase: probes to test memory
            if random.random() < 0.7:
                turn = generate_probe_turn(turn_idx, all_facts, min_distance=10)
            else:
                turn = generate_filler_turn(turn_idx)

        turns.append(turn)

        # Estimate tokens
        total_tokens += estimate_tokens(turn.user_text)
        if turn.assistant_text:
            total_tokens += estimate_tokens(turn.assistant_text)
        else:
            # Estimate assistant response for non-filler turns
            total_tokens += 50

    return Trajectory(
        trajectory_id=trajectory_id,
        num_turns=len(turns),
        turns=turns,
        all_facts=[asdict(f) for f in all_facts],
        estimated_tokens=total_tokens,
    )


def generate_dataset(
    num_trajectories: int = 15,
    min_turns: int = 30,
    max_turns: int = 50,
    output_path: str = "dataset_long.json"
):
    """Generate dataset with longer trajectories."""
    trajectories = []

    for i in range(num_trajectories):
        traj = generate_trajectory(i, min_turns, max_turns)
        trajectories.append(asdict(traj))

    # Statistics
    total_turns = sum(t["num_turns"] for t in trajectories)
    total_probes = sum(
        1 for t in trajectories
        for turn in t["turns"]
        if turn["turn_type"] == "probe"
    )
    total_facts = sum(len(t["all_facts"]) for t in trajectories)
    total_tokens = sum(t["estimated_tokens"] for t in trajectories)

    dataset = {
        "metadata": {
            "num_trajectories": num_trajectories,
            "total_turns": total_turns,
            "total_probes": total_probes,
            "total_facts": total_facts,
            "total_estimated_tokens": total_tokens,
            "avg_turns_per_trajectory": total_turns / num_trajectories,
            "avg_probes_per_trajectory": total_probes / num_trajectories,
            "avg_tokens_per_trajectory": total_tokens / num_trajectories,
            "min_turns": min_turns,
            "max_turns": max_turns,
        },
        "trajectories": trajectories,
    }

    output_file = Path(output_path)
    with open(output_file, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Generated long dataset with {num_trajectories} trajectories")
    print(f"  Total turns: {total_turns}")
    print(f"  Total probes: {total_probes}")
    print(f"  Total facts: {total_facts}")
    print(f"  Estimated tokens: {total_tokens}")
    print(f"  Avg tokens/trajectory: {total_tokens / num_trajectories:.0f}")
    print(f"  Saved to: {output_file}")

    return dataset


if __name__ == "__main__":
    random.seed(42)
    generate_dataset(
        num_trajectories=15,
        min_turns=35,
        max_turns=50,
        output_path="dataset_long.json"
    )
