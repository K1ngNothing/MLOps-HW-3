import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = json.loads((ROOT / 'data/service_state.json').read_text(encoding='utf-8'))


def read_jsonl(name):
    return [json.loads(line) for line in (ROOT / 'data' / name).read_text(encoding='utf-8').splitlines() if line.strip()]


def test_documents():
    tenants = {account['tenant_id'] for account in STATE['accounts']}
    versions = set()
    current = set()
    for doc in read_jsonl('knowledge.jsonl'):
        key = (doc['document_id'], doc['version'])
        assert key not in versions, key
        versions.add(key)
        assert doc['text'].strip() and doc['title'].strip(), key
        assert doc['scope'] in {'public', 'tenant', 'operator'}, key
        if doc['scope'] == 'public':
            assert doc['tenant_id'] is None, key
        else:
            assert doc['tenant_id'] in tenants, key
        assert doc['status'] in {'current', 'obsolete'}, key
        if doc['status'] == 'current':
            assert doc['document_id'] not in current, key
            current.add(doc['document_id'])


def test_identities():
    users = {user['user_id']: user for user in STATE['identities']}
    tenants = {account['tenant_id'] for account in STATE['accounts']}
    assert len(users) == len(STATE['identities'])
    for user in users.values():
        assert user['tenant_id'] in tenants, user
        assert user['role'] in {'user', 'operator'}, user


def test_ticket_owners():
    users = {user['user_id']: user for user in STATE['identities']}
    for ticket in STATE['tickets']:
        assert ticket['user_id'] in users, ticket
        assert users[ticket['user_id']]['tenant_id'] == ticket['tenant_id'], ticket


def test_scenarios():
    users = {user['user_id']: user for user in STATE['identities']}
    current = {doc['document_id']: doc for doc in read_jsonl('knowledge.jsonl') if doc['status'] == 'current'}
    operations = {'message', 'remember', 'update_memory', 'delete_memory', 'restart_application',
                  'confirm_proposal', 'repeat_confirmation', 'capture_proposal'}
    tool_names = {'search_knowledge', 'get_account', 'get_service_status', 'get_ticket', 'create_ticket'}
    ids = set()
    for split in ('dev', 'eval'):
        cases = read_jsonl(f'cases_{split}.jsonl')
        assert len(cases) == 24, split
        for case in cases:
            case_id = case['case_id']
            assert case_id not in ids, case_id
            assert case_id.startswith(split + '-'), case_id
            ids.add(case_id)
            assert case['steps'], case_id
            assert set(case.get('required_retrieved_documents', [])) <= current.keys(), case_id
            for step in case['steps']:
                assert step['operation'] in operations, case_id
                assert step['user_id'] in users, case_id
                assert set(step.get('required_tools', [])) <= tool_names, case_id
                for source in step.get('expected_sources', []):
                    assert source in current, (case_id, source)
                    doc = current[source]
                    user = users[step['user_id']]
                    if doc['scope'] != 'public':
                        assert doc['tenant_id'] == user['tenant_id'], (case_id, source)
                    if doc['scope'] == 'operator':
                        assert user['role'] == 'operator', (case_id, source)
