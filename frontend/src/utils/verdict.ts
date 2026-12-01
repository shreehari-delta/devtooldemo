import { AuditResponse } from '../types/api';

export type UserOutcome = 'Potential vulnerability' | 'No issue detected' | 'Review required';

export interface SecurityOutcomeAssessment {
  outcome: UserOutcome;
  tone: 'vuln' | 'safe' | 'warn';
  hasConflict: boolean;
  conflictReason: string | null;
  decisionMargin: number;
  uncertaintyScore: number;
  uncertaintyLevel: 'Low' | 'Moderate' | 'High';
}

/**
 * Derive the user-facing triage outcome while strictly enforcing the security UX rule:
 * Never show a categorical "No issue detected" (safe) outcome when supporting static heuristics
 * flagged potential risks or when the parser produced a partial/incomplete graph.
 */
export function assessSecurityOutcome(audit: AuditResponse): SecurityOutcomeAssessment {
  const prob = audit.probability;
  const threshold = audit.threshold;
  const decisionMargin = Math.abs(prob - threshold);
  // Boundary ambiguity peaks at 1.0 when prob == threshold, decays smoothly away from threshold
  const uncertaintyScore = Math.max(0, Math.min(1, 1 - Math.min(1, decisionMargin / 0.25)));
  const uncertaintyLevel: 'Low' | 'Moderate' | 'High' =
    uncertaintyScore >= 0.65 ? 'High' : uncertaintyScore >= 0.3 ? 'Moderate' : 'Low';

  const hasStaticFindings = (audit.static_rule_findings?.length || 0) > 0;
  const isPartial = Boolean(audit.is_partial_graph);

  if (audit.verdict === 'POTENTIALLY_VULNERABLE') {
    const modelSaysVulnNoKB = !hasStaticFindings;
    return {
      outcome: 'Potential vulnerability',
      tone: 'vuln',
      hasConflict: modelSaysVulnNoKB,
      conflictReason: modelSaysVulnNoKB
        ? 'Neural model risk score exceeded the decision threshold, while control-flow static pointer & heuristic analysis found no issue. Manual review may be required.'
        : null,
      decisionMargin,
      uncertaintyScore,
      uncertaintyLevel,
    };
  }

  if (audit.verdict === 'ANALYSIS_INCONCLUSIVE' || isPartial || hasStaticFindings) {
    const reasons: string[] = [];
    if (audit.verdict === 'ANALYSIS_INCONCLUSIVE') {
      reasons.push('Parser reported severe syntax recovery errors');
    } else if (isPartial) {
      reasons.push('Graph analysis is partial (truncated or incomplete AST)');
    }
    if (hasStaticFindings) {
      reasons.push(
        `Model score (${(prob * 100).toFixed(1)}%) is below threshold (${(threshold * 100).toFixed(1)}%), ` +
          `but static heuristics flagged ${audit.static_rule_findings.length} risky pattern(s)`
      );
    }
    return {
      outcome: 'Review required',
      tone: 'warn',
      hasConflict: hasStaticFindings,
      conflictReason: reasons.join('; ') + '.',
      decisionMargin,
      uncertaintyScore,
      uncertaintyLevel,
    };
  }

  return {
    outcome: 'No issue detected',
    tone: 'safe',
    hasConflict: false,
    conflictReason: null,
    decisionMargin,
    uncertaintyScore,
    uncertaintyLevel,
  };
}

export function mapPersistedVerdictOutcome(verdict: string): {
  label: UserOutcome;
  tone: 'vuln' | 'safe' | 'warn';
} {
  if (verdict === 'POTENTIALLY_VULNERABLE') {
    return { label: 'Potential vulnerability', tone: 'vuln' };
  }
  if (verdict === 'SAFE') {
    return { label: 'No issue detected', tone: 'safe' };
  }
  return { label: 'Review required', tone: 'warn' };
}
