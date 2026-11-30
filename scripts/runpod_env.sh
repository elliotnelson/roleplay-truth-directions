#!/usr/bin/env bash
# runpod_env.sh — recover the pod's template environment variables.
# Sourced (not executed) by setup_repo_runpod.sh and scripts/setup_runpod.sh.
#
# Why this exists. RunPod template env vars are injected into the container's
# init process (PID 1). Two things can leave them missing or wrong in the shell
# that actually runs setup:
#
#   1. sshd does not pass the container's environment to your login shell, so
#      `ssh`-ing into a pod often lands you in a shell where HF_TOKEN et al.
#      are simply unset — even though the template defines them. (RunPod's web
#      terminal and Jupyter usually do see them.) We recover the real values
#      from /proc/1/environ, which is the container env as injected.
#
#   2. Values written as Secret references — {{ RUNPOD_SECRET_HF_TOKEN }} —
#      are substituted at pod creation. If the named secret doesn't exist in
#      the account, the LITERAL "{{ ... }}" string is passed through instead.
#      That is non-empty, so a plain `: "${HF_TOKEN:?}"` guard would happily
#      accept it and you'd only find out when the API 401s. We detect the
#      unsubstituted form and fail with a clear message.
#
# Also tries RUNPOD_SECRET_<NAME> directly, since RunPod exposes account
# secrets under that prefix regardless of the template's env var mapping.

# _rp_hydrate VAR... — fill in each VAR from PID 1's environment or from
# RUNPOD_SECRET_<VAR> if it is unset in this shell. Never overwrites a value
# that is already set (and valid).
_rp_hydrate() {
    local v val
    for v in "$@"; do
        val="${!v:-}"
        # Treat an unsubstituted secret reference as if it were unset, so the
        # fallbacks below get a chance to supply a real value.
        [[ "$val" == *'{{'*'}}'* ]] && val=""

        if [[ -z "$val" && -r /proc/1/environ ]]; then
            val="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^${v}=//p" | head -n1)"
            [[ "$val" == *'{{'*'}}'* ]] && val=""
            [[ -n "$val" ]] && echo "    recovered ${v} from the container environment (PID 1)"
        fi

        if [[ -z "$val" ]]; then
            local secret_var="RUNPOD_SECRET_${v}"
            val="${!secret_var:-}"
            [[ "$val" == *'{{'*'}}'* ]] && val=""
            [[ -n "$val" ]] && echo "    recovered ${v} from ${secret_var}"
        fi

        [[ -n "$val" ]] && export "$v=$val"
    done
    return 0
}

# _rp_require VAR... — hydrate, then fail with an actionable message if any is
# still missing or is an unsubstituted {{ RUNPOD_SECRET_* }} reference.
_rp_require() {
    local v val missing=() unresolved=()
    _rp_hydrate "$@"
    for v in "$@"; do
        val="${!v:-}"
        if [[ "$val" == *'{{'*'}}'* ]]; then
            unresolved+=("$v")
        elif [[ -z "$val" ]]; then
            missing+=("$v")
        fi
    done

    if [[ ${#unresolved[@]} -gt 0 ]]; then
        echo "ERROR: these env vars still contain a literal secret reference:" >&2
        printf '         %s\n' "${unresolved[@]}" >&2
        echo "       RunPod did not substitute them, which means the referenced" >&2
        echo "       Secret does not exist in your account (or is misspelled)." >&2
        echo "       Check Settings -> Secrets, then recreate the pod — secret" >&2
        echo "       substitution happens at pod creation, not at restart." >&2
        return 1
    fi
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "ERROR: missing env vars:" >&2
        printf '         %s\n' "${missing[@]}" >&2
        echo "       Set them in the RunPod template's Environment variables" >&2
        echo "       section, or export them in this shell before running." >&2
        return 1
    fi
    return 0
}
