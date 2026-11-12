# Engineering On-Call Guide

This fictional on-call guide for Lumen Ridge Software is sample content for the knowledge assistant demo.

## Rotation

Each backend team runs a weekly on-call rotation that starts every Monday at 10:00 AM Eastern time. Engineers join the rotation after completing three shadow shifts. An on-call engineer receives a stipend of 400 dollars per week on call, plus one extra day off after any week with an overnight page.

## Severity Levels

Incidents are classified from SEV1 to SEV4. A SEV1 is a full outage or a data breach affecting customers. A SEV2 is a major feature that is unavailable for many customers. SEV3 and SEV4 cover partial degradation and minor bugs.

## Response Times

The on-call engineer must acknowledge a SEV1 or SEV2 page within 15 minutes. For SEV1 incidents, an incident commander is assigned and a status page update is posted within 30 minutes. SEV3 issues are acknowledged within 4 business hours.

## Escalation

If the primary on-call engineer does not acknowledge a page within 15 minutes, the page escalates to the secondary on-call engineer. If neither responds within 30 minutes, the page escalates to the engineering manager.

## Postmortems

Every SEV1 and SEV2 incident requires a blameless postmortem. The postmortem document is due within 5 business days of the incident and must list action items with owners and due dates.
