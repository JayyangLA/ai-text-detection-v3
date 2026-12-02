"""Deterministic constraints; model advice is never a word-count authority."""
import json
import re

def length_report(text):
    n=len(text.split())
    return {'word_count':n,'count_rule':'Python str.split whitespace words',
            'allowed_min':40,'allowed_max':120,'within_allowed_range':40<=n<=120,
            'preferred_min':70,'preferred_max':90,'within_preferred_range':70<=n<=90}

def validate_review(raw,draft,finish_reason='stop'):
    result={'accepted_issues':[],'rejected_issues':[],'parse_status':'valid',
            'forwarded_word_count':0,'length_report':length_report(draft)}
    if finish_reason!='stop':
        result['parse_status']='incomplete_response'
        return result
    try:
        obj=json.loads(raw)
        if not isinstance(obj,dict) or set(obj)!={'issues'} or not isinstance(obj['issues'],list):
            raise ValueError('schema')
    except (ValueError,TypeError):
        result['parse_status']='invalid_json_or_schema'
        return result
    for i,item in enumerate(obj['issues']):
        reason=None
        if not isinstance(item,dict) or set(item)!={'quote','suggestion'} or not all(isinstance(item[k],str) for k in item):
            reason='invalid_issue_schema'
        elif not item['quote'].strip() or item['quote'] not in draft:
            reason='quote_not_in_draft'
        elif not item['suggestion'].strip():
            reason='empty_suggestion'
        elif re.search(r'\b(word|words|length|paragraph|shorten|condense|verbosity|verbose|concise|brevity|token|tokens)\b',item['suggestion'],re.I):
            reason='format_or_length_owned_by_tool'
        elif len(result['accepted_issues'])>=3:
            reason='issue_count_limit'
        elif result['forwarded_word_count']+len((item['quote']+' '+item['suggestion']).split())>80:
            reason='feedback_word_budget'
        if reason:
            result['rejected_issues'].append({'index':i,'reason':reason,'raw_issue':item})
        else:
            result['accepted_issues'].append(item)
            result['forwarded_word_count']+=len((item['quote']+' '+item['suggestion']).split())
    return result

def revision_feedback(validated):
    return json.dumps({'content_issues':validated['accepted_issues'],
                       'authoritative_length_check':validated['length_report'],
                       'note':'Content advice may be wrong; verify against evidence. The count is program-computed.'},
                      ensure_ascii=False)
