"""Replace only LMMS Git metadata lookup; no subprocess or metric changes."""
def install():
    import lmms_eval.utils as utils
    import lmms_eval.evaluator as evaluator
    def no_git_metadata():
        return None
    utils.get_git_commit_hash = no_git_metadata
    evaluator.get_git_commit_hash = no_git_metadata
    return no_git_metadata
